# DeepSeek V4.1 Flash 1214 on two DGX Sparks

I ran [the 2.8 bpw checkpoint](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw/tree/a3b1cfea181a49f459b0a7874b98cb1a94837472) on two 128 GB GB10s. The gate and up weights have a separate block for each rank. [Patch 01](patches/01-rank-block.patch) teaches `vllm_exl3_moe` to load them. **Use the checkpoint as downloaded.** You don't need to convert it, build vLLM or install a fork.

| Start with | Per-request limit, including output | What I tested |
|---|---:|---|
| `--profile text` (default) | 1,048,576 tokens, no images | Retrieved a code from 1,000,000 uncached input tokens. First token in 606.4 s. |
| `--profile vision` | 131,072 tokens, one image | Read a code and identified the image in a 130,336-token request. First token in 53.5 s. |

One million tokens uses nearly the whole shared cache. Leave both machines idle apart from the server. [Measurements and limits](RESULTS.md) include short decode speeds, memory headroom, the cold prompts and cached follow-ups.

## Before starting

- On both Sparks: Docker with NVIDIA GPU access, local NVMe, Python 3.10+, Bash, `sha256sum`, `ip`, `rsync`, `curl` and a configured RoCE link. I used driver `580.196.07` and two active 200 Gb/s ports per Spark. Check `rdma link show` and `ip -br -4 addr` on each. The example uses the same interface names on both machines. The selected port needs one global IPv4 address per Spark, with a direct route to the peer.
- Use a trusted private fabric. The containers use host networking and IPC. Allow rank communication, including TCP 25000, UDP 25001 for peer health and the ports NCCL/Gloo negotiate. The chat API binds only to `127.0.0.1:8000` on the head.
- On the controller: Bash, Python 3.10+, `rsync`, and noninteractive SSH to each Spark with permission to run Docker. The controller can be a laptop. No CUDA or Python packages are needed there.

### Weights on each Spark

If you already have the quant and **both 1214 Engram shards**, skip these downloads. Point `--model` below at the same absolute path on both machines. Use real files in a clean directory. Budget 407 GB per machine for the model, plus the container image, compiler caches and download space.

```bash
model="$HOME/models/deepseek-1214-exl3"
hf download Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw \
  --revision a3b1cfea181a49f459b0a7874b98cb1a94837472 --local-dir "$model"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --local-dir "$model"
echo "$model"
```

### Launch from the controller

Replace the SSH names and the model path. Set `--nic` and `--hca` to the matching netdev and RDMA device from `rdma link show`. The example lists both connected adapters for NCCL. If you have only one, omit `--nccl-hcas` to use just `--hca`; I measured the two-port setup.

```bash
git clone -b serve/deepseek-1214-spark --single-branch https://github.com/avifenesh/drinkme.git
cd drinkme/recipes/deepseek-1214-spark
head=spark-a
worker=spark-b
pair=(--head "$head" --worker "$worker" --model /home/USER/models/deepseek-1214-exl3
      --nic enp1s0f0np0 --hca rocep1s0f0 --nccl-hcas rocep1s0f0,roceP2p1s0f0)
python3 -u pair.py prepare "${pair[@]}"
python3 -u pair.py up "${pair[@]}"
ssh "$head" 'python3 ~/.cache/drinkme-1214/recipe/probe.py smoke'
```

`prepare` copies this directory, pulls the pinned image if missing, verifies the files, exercises both rank selections and the chat encoder on CPU, then compiles the CUDA extensions **before** loading weights. The first integrity check reads 407 GB per node. Reuse the same cache and run `prepare` again after updating the recipe. `up` verifies both copies, starts both ranks and waits up to 20 minutes for the API. My first text boot took 324 seconds after preparation.

Ask a question from the controller:

```bash
ssh "$head" 'curl -fsS http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d @-' <<'JSON'
{"model":"dsv41","messages":[{"role":"user","content":"What is 13 times 17? Reply with just the integer."}],"temperature":0,"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}
JSON
```

For a local client, run `ssh -N -L 8000:127.0.0.1:8000 "$head"` and use `http://127.0.0.1:8000/v1` with model `dsv41`. Allow at least 15 minutes for a cold million-token prefill. Prompts, chat framing and generated tokens share the context limit.

```bash
python3 pair.py status "${pair[@]}"
python3 pair.py logs "${pair[@]}"
ssh "$head" 'python3 ~/.cache/drinkme-1214/recipe/probe.py long --length 65536 --followup'
python3 pair.py down "${pair[@]}"
```

### Switch to vision

Stop text first. The vision profile enables the existing tower and aligner, reduces the KV reservation and allows one `image_url` block per prompt. The target processes the image; DSpark receives text-only draft inputs. I didn't need to convert the vision weights.

```bash
python3 -u pair.py up "${pair[@]}" --profile vision
ssh "$head" 'python3 ~/.cache/drinkme-1214/recipe/probe.py vision'
ssh "$head" 'python3 ~/.cache/drinkme-1214/recipe/probe.py vision-long'
python3 pair.py down "${pair[@]}"
```

The [vision probe](probe.py) sends PNG data URLs to `/v1/chat/completions`. Run probes with no other clients: they check server-wide counters.

## If startup fails

- **Wrong weights:** [verify.py](verify.py) checks 112 files including 91 shards. Engram layers 1 and 14 map to shards 47 and 48. The 1017 files have the same sizes and different hashes. [The manifest](checkpoint.sha256) pins the bytes. The verifier ignores only the card in that manifest. It remembers successful shard hashes by digest, device, inode, size, mtime and ctime in `~/.cache/drinkme-1214/verified.json`. Move that file aside to force a full rehash.
- **Memory:** start with at least 112 GiB `MemAvailable` per node. GB10 shares RAM with the CPU. Check `MemFree` too: after a large download, reclaimable page cache can leave less free memory than CUDA expects. I used freshly cleared file caches on idle nodes. A clean reboot before `up` is another way to start with free RAM. The supervisor stops a rank below 1.5 GiB available. It also stops on peer loss after 90 seconds. `--until UNIX_SECONDS` sets an optional absolute stop time.
- **Network:** check the IPv4 route, GID, connected adapters and `TP2 peer heartbeat established` on both ranks. Look for `EXL3 RDMA all-reduce: rank` in the logs. The image can warn about missing DeepSelect and unsupported FlashInfer all-reduce even when the EXL3 path is active.
- **Recovery:** `down` stops only the labeled `drinkme-1214` containers and saves their logs under `~/.cache/drinkme-1214/serve-*.log`. Failed starts do this automatically for that launch ID. `jit/memory.csv` records Unix time and Linux `MemAvailable` in KiB. Keep the same `--dir` and `--cache` on all commands if you override them.

## Which engine?

My original setup used local overlays on [Sybil's Spark image](https://github.com/sybil-solutions/local-ai-images/tree/main/deepseek-v4.1-flash-exl3-spark). The image packages [sudoingX v1.1](https://github.com/sudoingX/dgx-spark-deepseek-v41/tree/cc59c3609e8e671418f39eb92aa16b0e4f770b77), vLLM `6e517b15c1833cf72a7f557ee32524d98682e617` plus its patches, and ExLlamaV3 `151539c77abc7ab7425d30da7a4e8e3c5c154e7b`. The image alone was built for 1017. [node.sh](node.sh) pins the public arm64 image by digest. [install.sh](install.sh) applies the six [patches](patches/) inside each disposable container and checks the installed sources before and after.

The 1214 tokenizer needs more than the same `tokenizer.json`. [Patch 02](patches/02-chat-1214.patch) passes the intact result of `encode_messages` to DeepSeek's [1214 `tokenize_prompt`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/encoding/README.md). This keeps quoted control strings in user and tool text literal while preserving template markers and real images. Patches 03–06 cover memory layout, prompt kernels, decode and transport. The underlying project notices are preserved in [NOTICE](NOTICE), [NOTICE.tensorfold](NOTICE.tensorfold) and [LICENSE.exllamav3](LICENSE.exllamav3).
