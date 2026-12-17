#!/bin/bash
set -u
W=$HOME/gdiag; cd $W; LC=$W/llama.cpp; Q=$LC/build-mmq/bin/llama-quantize; P=$LC/build-mmq/bin/llama-perplexity
q(){ name=$1; shift; [ -f $name.gguf ] || $Q "$@" base.gguf $name.gguf Q8_0 > out/q-$name.log 2>&1; }
q q8_embd_attnout --token-embedding-type bf16 --tensor-type attn_output=bf16
q q8_embd_attnall --token-embedding-type bf16 --tensor-type attn_output=bf16 --tensor-type attn_q=bf16 --tensor-type attn_k=bf16 --tensor-type attn_v=bf16
for m in q8_embd_attnout q8_embd_attnall; do
  for fa in on off; do
    $P -m $m.gguf -c 512 --chunks 64 -ngl 999 -fa $fa --kl-divergence-base base-mmq-fa$fa-ngl999-c64.kld --kl-divergence > out/kl-$m-fa$fa.log 2>&1
    echo "mmq_fa${fa}_$m $(grep -E 'Mean    KLD|Maximum KLD|99.9%   KLD|99.0%   KLD|Median  KLD|Same top p' out/kl-$m-fa$fa.log | tr -s ' ' | tr '\n' '|')" | tee -a out/summary.txt
  done
done
ls -la *.gguf | awk '{print $5, $9}' > out/sizes.txt
echo MORE_DONE
