#!/usr/bin/env bash
# Install into this container's ephemeral writable layer only.
set -euo pipefail
cd /usr/local/lib/python3.12/dist-packages
sha256sum --quiet -c /recipe/before.sha256
for p in /recipe/patches/*.patch; do
    patch --quiet --batch --forward --fuzz=0 -p1 < "$p"
done
sha256sum --quiet -c /recipe/after.sha256
# Patch creates new mtimes on every boot. JIT module names include the source
# digest, so stable mtimes let Ninja reuse the matching prebuilt module.
touch -d @1767225600 vllm_exl3_moe/csrc/exl3_{mrow,rdma,smoe}.cu
cp /recipe/kernels/*.py .
# Copy from the pinned snapshot, never import arbitrary code from the model directory.
echo 'bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f  /model/encoding/encoding.py' | sha256sum --quiet -c -
cp /model/encoding/encoding.py vllm/tokenizers/deepseek_v41_encoding.py
mkdir -p /opt/fi_dec16
cp /opt/dsv41/recipe/data/flashinfer/sparse_mla_sm120_cpb.gb10_dec16.json /opt/fi_dec16/sparse_mla_sm120_cpb.json
echo "1214: verified image sources, applied 6 patch groups and installed the pinned prompt encoder"
exec "$@"
