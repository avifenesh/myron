# DeepSeek V4.1 Flash 1214 on two DGX Sparks

Run [the 2.8 bpw checkpoint](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) with **`pair.py` in this directory**. It starts one vLLM server across two 128 GB DGX Sparks. The head serves the API. The worker holds the other half of the model. The launcher installs [the rank-block loader](patches/01-rank-block.patch) in both containers. Stock `vllm serve` can't read this layout.

## Quick start

Run these commands **once on your laptop or another machine that can SSH into both Sparks**. Replace `spark-a` and `spark-b` with the names you use for SSH. You need Git, Python 3.10+ and `rsync` on that machine.

Both Sparks need NVIDIA Docker, `rsync`, a working RoCE link between them, and SSH access that can run Docker without a password. Use these commands if you already put the weights in `~/models/deepseek-1214-exl3` or `~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` on both Sparks:

```bash
git clone --depth 1 https://github.com/avifenesh/myron.git
cd myron/docs/quant/recipes/deepseek-1214-spark
python3 pair.py launch --head spark-a --worker spark-b
```

- **Different folder?** Add `--model /absolute/path/on/both/sparks` to the last line. Use the directory containing `model.safetensors.index.json`, not the path on your laptop.
- **Missing weights or Engram files?** Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) on both Sparks and add `--download` to the last line. Allow **407 GB per Spark** plus space for the image and caches. A fresh download goes to `~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` unless you set `--model`.
- **Already cloned `drinkme`?** That repository is archived, and its `main` has this same recipe in `recipes/deepseek-1214-spark`. Changes land in Myron now, and the launcher finds the caches it already made on the Sparks. The original `6016159` snapshot predates `launch` and `ask`.

`launch` finds the RoCE ports, pulls the pinned image if needed, verifies the weights, builds the CUDA extensions and starts both ranks. `--download` fetches only missing files from the two pinned revisions. The first verification reads 407 GB on each Spark. In my [fresh-clone check](RESULTS.md#first-launch-from-a-public-clone), compilation took about five minutes per Spark in parallel, then startup took another five minutes.

Wait for **`First request: 13 × 17 = 221`** and **`Ready`**. The command returns and both containers keep running. Try your own question from the same terminal:

```bash
python3 pair.py ask --head spark-a --prompt "Why is the sky blue? Answer in one sentence."
```

Stop both ranks when you're done:

```bash
python3 pair.py down --head spark-a --worker spark-b
```

## Choose text or vision

| Start with | Per-request limit, including output | What I tested |
|---|---:|---|
| `--profile text` (default) | 1,048,576 tokens, no images | Retrieved a code from 1,048,064 uncached input tokens. First token in 525.4 s. |
| `--profile vision` | 131,072 tokens, one image | Read a code and identified the image in a 130,336-token request. First token in 77.8 s. |

One million tokens uses nearly the whole shared cache. Leave both machines idle apart from the server. The [measurements](RESULTS.md) include the short decode runs, available memory, cold prompts and cached follow-ups.

To enable images, add `--profile vision` to `launch`. If text is already running, stop it first. Once you've prepared the nodes, `up` starts either profile without rebuilding. Repeat your `--model` option if you chose a custom path.

```bash
python3 pair.py down --head spark-a --worker spark-b
python3 pair.py up --head spark-a --worker spark-b --profile vision
ssh spark-a 'python3 ~/.cache/drinkme-1214/recipe/probe.py vision'
```

The [vision probe](probe.py) sends four PNGs to `/v1/chat/completions`. The target processes one `image_url` block per request. DSpark sees text only. I used the checkpoint's tower and aligner without conversion.

## Connect an OpenAI-compatible client

The API listens on the **head's** loopback address. To use it from your laptop, leave this SSH tunnel running in a separate terminal:

```bash
ssh -N -L 8000:127.0.0.1:8000 spark-a
```

Use base URL `http://127.0.0.1:8000/v1` and model `dsv41`. In another terminal on your laptop:

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"What is 13 times 17? Reply with just the integer."}],"temperature":0,"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}'
```

Allow at least 15 minutes for a cold million-token prefill. Prompts, chat framing and generated tokens share the context limit.

## Manual setup and diagnostics

Use these steps if you want to control the download, select the network devices yourself or separate preparation from startup.

**On each Spark:** use local NVMe, Python 3.10+, Bash, `sha256sum`, `ip`, `rsync`, `curl`, Docker with NVIDIA GPU access and a configured RoCE link. I used driver `580.196.07` and two active 200 Gb/s ports per Spark. The containers use host networking and IPC on a trusted private fabric. Allow TCP 25000, UDP 25001 for peer health and the ports NCCL/Gloo negotiate.

To download manually, run this on **both** Sparks. Skip it if `launch --download` already fetched the weights.

```bash
model="$HOME/models/deepseek-1214-exl3"
hf download Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw \
  --revision a3b1cfea181a49f459b0a7874b98cb1a94837472 --local-dir "$model"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --local-dir "$model"
echo "$model"
```

**Back on the controller:** from the recipe directory, use `rdma link show` and `ip -br -4 addr` over SSH to identify the active ports. Discovery expects the same device names on both Sparks, one global IPv4 address on each selected interface and direct routes to the peer. Here is my explicit two-port configuration. For one port omit `--nccl-hcas`.

```bash
head=spark-a
worker=spark-b
pair=(--head "$head" --worker "$worker" --model /home/USER/models/deepseek-1214-exl3
      --nic enp1s0f0np0 --hca rocep1s0f0 --nccl-hcas rocep1s0f0,roceP2p1s0f0)
python3 -u pair.py prepare "${pair[@]}"
python3 -u pair.py up "${pair[@]}"
python3 pair.py status "${pair[@]}"
python3 pair.py logs "${pair[@]}"
ssh "$head" 'python3 ~/.cache/drinkme-1214/recipe/probe.py smoke'
ssh "$head" 'python3 ~/.cache/drinkme-1214/recipe/probe.py long --length 65536 --followup'
python3 pair.py down "${pair[@]}"
```

`prepare` copies this directory, verifies the files, exercises both rank selections and the 1214 chat encoder on CPU, then compiles the CUDA extensions before loading weights. Run it again after updating the recipe. `up` verifies both copies, starts both ranks and waits up to 20 minutes for the API. Run probes with no other clients: they check server-wide counters.

## If startup fails

- **Wrong weights:** [verify.py](verify.py) checks 112 files including 91 shards. Engram layers 1 and 14 map to shards 47 and 48. The 1017 files have the same sizes and different hashes. [The manifest](checkpoint.sha256) pins the bytes. The verifier ignores only the card in that manifest. It remembers successful shard hashes by digest, device, inode, size, mtime and ctime in `~/.cache/drinkme-1214/verified.json`. Move that file aside to force a full rehash.
- **Memory:** start with at least 112 GiB `MemAvailable` per node. GB10 shares RAM with the CPU. Check `MemFree` too: after a large download, reclaimable page cache can leave less free memory than CUDA expects. I used freshly cleared file caches on idle nodes. A clean reboot before `up` is another way to start with free RAM. The supervisor stops a rank below 1.5 GiB available. It also stops on peer loss after 90 seconds. `--until UNIX_SECONDS` sets an optional absolute stop time.
- **Network:** check the IPv4 route, GID, connected adapters and `TP2 peer heartbeat established` on both ranks. Look for `EXL3 RDMA all-reduce: rank` in the logs. The image can warn about missing DeepSelect and unsupported FlashInfer all-reduce even when the EXL3 path is active.
- **Recovery:** `down` stops only the labeled `drinkme-1214` containers and saves their logs under `~/.cache/drinkme-1214/serve-*.log`. Failed starts do this automatically for that launch ID. `jit/memory.csv` records Unix time and Linux `MemAvailable` in KiB. Keep the same `--dir` and `--cache` on all commands if you override them.
- **Shutdown logs:** I saw `EngineDeadError` after `[shutdown] API server: shutdown triggered` during an intentional `down`. If the API stops during a request, look for the earliest error on either rank, including a memory guard or heartbeat timeout.

## Which engine?

My original setup used local overlays on [Sybil's Spark image](https://github.com/sybil-solutions/local-ai-images/tree/main/deepseek-v4.1-flash-exl3-spark). The image packages [sudoingX v1.1](https://github.com/sudoingX/dgx-spark-deepseek-v41/tree/cc59c3609e8e671418f39eb92aa16b0e4f770b77), vLLM `6e517b15c1833cf72a7f557ee32524d98682e617` plus its patches, and ExLlamaV3 `151539c77abc7ab7425d30da7a4e8e3c5c154e7b`. The image alone was built for 1017. [node.sh](node.sh) pins the public arm64 image by digest. [install.sh](install.sh) applies the six [patches](patches/) inside each disposable container and checks the installed sources before and after.

The 1214 tokenizer needs more than the same `tokenizer.json`. [Patch 02](patches/02-chat-1214.patch) passes the intact result of `encode_messages` to DeepSeek's [1214 `tokenize_prompt`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/encoding/README.md). This keeps quoted control strings in user and tool text literal while preserving template markers and real images. Patches 03–06 cover memory layout, prompt kernels, decode and transport. The underlying project notices are preserved in [NOTICE](NOTICE), [NOTICE.tensorfold](NOTICE.tensorfold) and [LICENSE.exllamav3](LICENSE.exllamav3).
