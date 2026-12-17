# Run on Linux from a checkout of this branch, with the pinned pack in ./pack
# (Avifenesh/Qwen4-35B-A3B-drinkme-W8-QLoRA at b418ccb8, drinkme.json sha256 0b4454e0...,
# only drinkme.json, text.safetensors and ngram-*.safetensors), and c15f883's reader copied in
# as myron/quant/affine/checkpoint_c15.py for the comparison arm.
set -u
for arm in serial 4 8; do python bench_read.py $arm . myron.quant.affine.checkpoint pack; done
mkdir -p /dev/shm/q4t && cp pack/drinkme.json pack/ngram-0[0-3].safetensors /dev/shm/q4t/
for mod in checkpoint_c15 checkpoint; do EVICT=0 python bench_read.py 4 . myron.quant.affine.$mod /dev/shm/q4t; done
rm -rf /dev/shm/q4t
