#!/bin/bash
# Sequential dev-panel comparison on one RTX PRO 6000: panel, GPU tests, TF-IDF, then three recipe arms.
set -u
W=$HOME/dev; cd $W
rm -rf out panel src; mkdir -p out src; tar -xf src.tar -C src
t(){ echo "$(date -u +%FT%TZ) $*" | tee -a out/phases.txt; }
t start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee out/gpus.txt
[ -x env/bin/python ] || uv venv -q --python 3.13 env
uv pip install -q --python env/bin/python --torch-backend auto -c src/docs/quant/constraints.txt peft==0.22.0 pytest pyarrow scikit-learn -e './src[quant]' 2>&1 | tail -3
env/bin/python -c "import torch,triton,transformers;print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),triton.__version__,transformers.__version__)" | tee out/env.txt
(cd src && PYTHONPATH=$PWD ../env/bin/python -m pytest tests/test_qwen_style_readout.py tests/test_qwen_style_data.py -q -o addopts="" -p no:cacheprovider -rs 2>&1 | tail -6) | tee out/tests.txt
(cd src && ../env/bin/python experiments/qwen_style/books.py $W/panel --windows 30,15 --chars 3000) 2>&1 | tail -5 | tee out/panel.txt
[ -f panel/test.jsonl ] || { t panel_failed; exit 1; }
sha256sum panel/*.jsonl | tee out/panel-sha256.txt
env/bin/python tfidf.py panel/train.jsonl panel/test.jsonl | tee out/tfidf.json
[ -f pack/drinkme.json ] && [ $(ls pack/*.safetensors 2>/dev/null | wc -l) -ge 60 ] || HF_XET_CHUNK_CACHE_SIZE_BYTES=0 env/bin/python -m myron.quant.affine.fetch q38 pack > out/fetch.log 2>&1
t fetch_done
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 DRINKME_AFFINE_READ_WORKERS=4
n=$(wc -l < panel/train.jsonl); steps=$(( (n + 7) / 8 * 4 )); warm=$(( steps / 10 ))
common="--model q38 --profile a100 --source $W/pack --train panel/train.jsonl --validation panel/test.jsonl --length 512 --micro 1 --accumulate 8 --rank 16 --epochs 4 --seed 42"
for arm in constant cosine cosine_pool; do
  case $arm in
    constant) extra="" ;;
    cosine) extra="--warmup $warm --min-lr-ratio 0.1" ;;
    cosine_pool) extra="--warmup $warm --min-lr-ratio 0.1 --pool-layers 16,32,48,64" ;;
  esac
  t ${arm}_start
  env/bin/python -u -m myron.cli train-style $common $extra --out out/$arm > out/$arm.log 2>&1 || t ${arm}_failed
  t ${arm}_done
done
echo ALL_DONE
