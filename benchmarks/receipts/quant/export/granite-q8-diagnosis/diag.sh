#!/bin/bash
# Granite-3.3-8B Q8_0 KL tail diagnosis in llama.cpp: kernel paths, flash attention, CPU, and per-tensor-class BF16 overrides.
set -u
W=$HOME/gdiag; cd $W; mkdir -p out
t(){ echo "$(date -u +%FT%TZ) $*" | tee -a out/phases.txt; }
t start
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee out/gpu.txt
LC=$W/llama.cpp
[ -d $LC ] || git clone -q https://github.com/ggml-org/llama.cpp $LC
git -C $LC checkout -q 7b923e60af99239b876f33c192b736623ab573cf
pip_cmake=$(command -v cmake || (uv tool install -q cmake >/dev/null 2>&1; echo $HOME/.local/bin/cmake))
for b in mmq cublas; do
  flags="-DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF"
  [ $b = cublas ] && flags="$flags -DGGML_CUDA_FORCE_CUBLAS=ON"
  [ -x $LC/build-$b/bin/llama-perplexity ] || { $pip_cmake -S $LC -B $LC/build-$b $flags > out/build-$b.log 2>&1 && $pip_cmake --build $LC/build-$b -j $(nproc) --target llama-quantize llama-perplexity >> out/build-$b.log 2>&1; }
done
t built
[ -x conv/bin/python ] || { uv venv -q --python 3.12 conv && uv pip install -q --python conv/bin/python -r $LC/requirements/requirements-convert_hf_to_gguf.txt datasets; }
SNAP=$(env HF_HUB_DISABLE_PROGRESS_BARS=1 conv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('ibm-granite/granite-3.3-8b-instruct', revision='51dd4bc2ade4059a6bd87649d68aa11e4fb2529b', allow_patterns=['*.json','*.safetensors','*.txt','tokenizer*']))")
[ -f base.gguf ] || conv/bin/python $LC/convert_hf_to_gguf.py $SNAP --outfile base.gguf --outtype bf16 > out/convert.log 2>&1
conv/bin/python - <<'EOF' > heldout.txt
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", revision="b08601e04326c79dfdd32d625aee71d232d685c3")
print("\n\n".join(t for t in ds["text"] if t.strip()))
EOF
t data_ready
Q=$LC/build-mmq/bin/llama-quantize
q(){ name=$1; shift; [ -f $name.gguf ] || $Q "$@" base.gguf $name.gguf Q8_0 > out/q-$name.log 2>&1; }
q q8
q q8_embd --token-embedding-type bf16
q q8_ffndown --tensor-type ffn_down=bf16
q q8_attnout --tensor-type attn_output=bf16
q q8_embd_ffndown --token-embedding-type bf16 --tensor-type ffn_down=bf16
q q8_attnqkv --tensor-type attn_q=bf16 --tensor-type attn_k=bf16 --tensor-type attn_v=bf16
q q8_ffnup --tensor-type ffn_up=bf16 --tensor-type ffn_gate=bf16
$Q base.gguf q6k.gguf Q6_K > out/q-q6k.log 2>&1
t quantized
kl(){ # build fa ngl chunks label model
  b=$1; fa=$2; ngl=$3; ch=$4; label=$5; m=$6
  P=$LC/build-$b/bin/llama-perplexity
  base=base-$b-fa$fa-ngl$ngl-c$ch.kld
  [ -f $base ] || $P -m base.gguf -f heldout.txt -c 512 --chunks $ch -ngl $ngl -fa $fa --kl-divergence-base $base > out/base-$b-fa$fa-ngl$ngl.log 2>&1
  $P -m $m.gguf -c 512 --chunks $ch -ngl $ngl -fa $fa --kl-divergence-base $base --kl-divergence > out/kl-$label.log 2>&1
  echo "$label $(grep -E 'Mean    KLD|Maximum KLD|99.9%   KLD|99.0%   KLD|Median  KLD|Same top p' out/kl-$label.log | tr -s ' ' | tr '\n' '|')" | tee -a out/summary.txt
}
kl mmq on 999 64 mmq_faon_q8 q8
kl mmq off 999 64 mmq_faoff_q8 q8
kl cublas on 999 64 cublas_faon_q8 q8
kl cublas off 999 64 cublas_faoff_q8 q8
kl mmq on 999 64 mmq_faon_q6k q6k
kl cublas on 999 64 cublas_faon_q6k q6k
for v in q8_embd q8_ffndown q8_attnout q8_embd_ffndown q8_attnqkv q8_ffnup; do kl mmq on 999 64 mmq_faon_$v $v; done
kl mmq off 0 8 cpu_q8 q8
kl mmq off 0 8 cpu_q6k q6k
t done
echo DIAG_DONE
