#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
image=ghcr.io/sybil-solutions/deepseek-v4.1-flash-exl3-spark@sha256:5817414f92e9bec0406dfc4575e16b282209f0cb1ead16fe53d51bac7ac9e9e4
model=${MODEL_DIR:-"$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw"}
# The original model card used a shorter directory. Reuse that download too.
if [[ -z ${MODEL_DIR:-} && ! -d $model && -d $HOME/models/deepseek-1214-exl3 ]]; then
    model="$HOME/models/deepseek-1214-exl3"
fi
cache=${CACHE_DIR:-"$HOME/.cache/drinkme-1214"}
nic=${FAB_IF:-enp1s0f0np0}
hca=${FAB_HCA:-rocep1s0f0}
name=drinkme-1214
label=org.drinkme.recipe=deepseek-1214-tp2
mkdir -p "$cache"/{jit,tilelang,triton}
args=(--env-file "$here/spark.env" --entrypoint bash
      -v "$here:/recipe:ro" -v "$model:/model:ro" -v "$cache/jit:/root/.cache"
      -v "$cache/tilelang:/root/.tilelang" -v "$cache/triton:/root/.triton")
case "$1" in
  pull)
    if docker image inspect "$image" >/dev/null 2>&1; then
        echo "Using local image $image"
    else
        exec docker pull "$image"
    fi
    ;;
  verify) exec python3 "$here/verify.py" "$model" "$cache" ;;
  download) exec python3 "$here/verify.py" "$model" "$cache" --download ;;
  check) exec docker run --rm --network none "${args[@]}" "$image" /recipe/install.sh python3 /recipe/check.py ;;
  build) exec docker run --rm --network none --gpus all "${args[@]}" "$image" /recipe/install.sh timeout 1200 python3 /recipe/prebuild.py ;;
  fabric) exec python3 "$here/fabric.py" "$nic" "$hca" ;;
  preflight)
    docker image inspect "$image" >/dev/null
    test -d /dev/infiniband
    python3 "$here/fabric.py" "$nic" "$hca"
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader
    if docker inspect "$name" >/dev/null 2>&1; then
        echo "Container $name already exists; inspect it before restarting." >&2
        exit 1
    fi
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$busy" ]]; then echo "GPU busy: $busy" >&2; exit 1; fi
    awk '/MemAvailable:/ {
        print $2, "KiB available"
        if ($2 < 112*1048576) {print "Need at least 112 GiB available on each idle Spark"; exit 1}
    }' /proc/meminfo
    ;;
  start)
    rank=${2:?rank}
    master=${3:?rank 0 fabric IPv4}
    profile=${4:-text}
    tag=${5:?launch ID}
    peer=${6:?peer fabric IPv4}
    [[ $rank == 0 || $rank == 1 ]] || exit 2
    read -r ip gid < <(python3 "$here/fabric.py" "$nic" "$hca")
    if [[ $rank == 0 ]]; then [[ $ip == "$master" ]]; else [[ $ip != "$master" ]]; fi
    python3 "$here/verify.py" "$model" "$cache"
    seqs=8; batch=3072; length=1048576; kv=2214592512; images=0
    graph='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,6,8,12,16,24,32,40,48],"max_cudagraph_capture_size":48}'
    case "$profile" in
      text) ;;
      vision)
        seqs=2; batch=2048; length=131072; kv=671088640; images=1
        graph='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,6,12],"max_cudagraph_capture_size":12}'
        ;;
      *) echo "expected text or vision" >&2; exit 2 ;;
    esac
    serve=(vllm serve /model --served-model-name dsv41 --host 127.0.0.1 --port 8000
           --tensor-parallel-size 2 --nnodes 2 --node-rank "$rank" --master-addr "$master" --master-port 25000
           --tokenizer-mode deepseek_v41 --gpu-memory-utilization 0.88 --load-format auto
           --max-model-len "$length" --max-num-seqs "$seqs" --max-num-batched-tokens "$batch"
           --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"disk_offload":true,"disk_threads":256}'
           --compilation-config "$graph" --kernel-config '{"enable_flashinfer_autotune":false}'
           --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
           --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}'
           --kv-cache-memory-bytes "$kv" --limit-mm-per-prompt "{\"image\":$images}")
    if [[ $rank == 1 ]]; then serve+=(--headless); fi
    if [[ ${TUNE:-0} == 1 ]]; then
        args+=(-e VLLM_DSPARK_DEPTH_FILE=/root/.cache/policy -e VLLM_DSPARK_DEPTH_LOG=128)
    fi
    exec docker run -d --name "$name" --label "$label" --label "org.drinkme.start=$tag" --network host --ipc host \
      --gpus all --device /dev/infiniband --ulimit memlock=-1 --ulimit stack=67108864 \
      -e TP_PEER_IP="$peer" -e TP_START_ID="$tag" -e SERVE_UNTIL="${SERVE_UNTIL:-0}" \
      -e NCCL_IB_HCA="${NCCL_HCAS:-$hca}" -e EXL3_RDMA_DEVICES="$hca" -e NCCL_IB_GID_INDEX="$gid" \
      -e NCCL_SOCKET_IFNAME="$nic" -e GLOO_SOCKET_IFNAME="$nic" -e TP_SOCKET_IFNAME="$nic" \
      -e VLLM_HOST_IP="$ip" "${args[@]}" "$image" /recipe/install.sh python3 /recipe/guard.py "${serve[@]}"
    ;;
  status|logs|stop)
    filters=(--filter "name=^/${name}$" --filter "label=$label")
    if [[ $1 != logs && -n ${2:-} ]]; then filters+=(--filter "label=org.drinkme.start=$2"); fi
    id=$(docker ps -aq --no-trunc "${filters[@]}")
    if [[ -z $id ]]; then
        echo "no recipe container"
        [[ $1 == stop ]] && exit 0
        exit 1
    fi
    case "$1" in
      status)
        docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$id"
        grep -E '^Mem(Available|Free):' /proc/meminfo
        ;;
      logs) exec docker logs --tail "${2:-60}" "$id" 2>&1 ;;
      stop)
        docker stop -t 15 "$id"
        docker logs --timestamps "$id" > "$cache/serve-$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
        docker rm "$id"
        ;;
    esac
    ;;
  *) echo "usage: bash node.sh pull|download|verify|check|build|fabric|preflight|start|status|logs|stop" >&2; exit 2 ;;
esac
