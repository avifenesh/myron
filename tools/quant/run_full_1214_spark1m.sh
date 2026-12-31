#!/usr/bin/env bash
set -euo pipefail
if (( BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] < 403 )); then
  echo "$0 needs bash 4.3 or later for wait -n, and this is $BASH_VERSION" >&2
  exit 2
fi

PY="${PYTHON:-python3}"
CKPT="${DRINKME_DSV41_CKPT:?Set DRINKME_DSV41_CKPT to native DeepSeek-V4.1-Flash-1214 directory}"
CAL="${DRINKME_DSV41_CAL:-./cal/cal_v3.safetensors}"
IDX="${DRINKME_DSV41_CAL_INDEX:-./cal/cal_v3_index.json}"
PANEL="${DRINKME_DSV41_PANEL:-./cal/panel.safetensors}"
PANEL_IDX="${DRINKME_DSV41_PANEL_INDEX:-./cal/panel_index.json}"
SCRIPTS="${DRINKME_DSV41_SCRIPTS:-./dsv41_quant}"
HCAP="${DRINKME_DSV41_HCAP:-./runs/hcap_drafter}"
RUN="${DRINKME_RUN_DIR:-./runs/dsv41_1214}"
SAUCE="$RUN/build_2d_sauce"
FINAL_CKPT="${DRINKME_DSV41_OUT_CKPT:-./checkpoints/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw}"

mkdir -p "$SAUCE/experts" "$SAUCE/dense" "$SAUCE/drafter" "$RUN/logs" "$RUN/kld_full40_sauce" "$(dirname "$FINAL_CKPT")"

stop_parts() {
  trap '' PIPE  # with "| tee", Ctrl-C ends the reader of the next line as well
  kill $(jobs -pr) 2>/dev/null || true
  echo "$1" >&2 || true
  for _ in {1..60}; do
    [[ -z $(jobs -pr) ]] && break
    sleep 1
  done
  kill -KILL $(jobs -pr) 2>/dev/null || true  # one that hangs in the driver does not end by itself
  wait
}
# Bash starts the parts with SIGINT ignored, so Ctrl-C has to reach them from here. A second one ends the launcher at once.
trap 'trap - INT TERM; stop_parts "Stopping the Pass-1 parts"; exit 130' INT
trap 'trap - INT TERM; stop_parts "Stopping the Pass-1 parts"; exit 143' TERM

echo "[1/4] Launching 4-GPU 40-Layer 2D-Staircase + Secret-Sauce Pass-1 + Fused Dense + Head..."
PIDS=()
for g in 0 1 2 3; do
  "$PY" -m myron.quant.pass1_sauce \
    --gpu "$g" --part "${g}/4" --layers "0-39" \
    --ckpt "$CKPT" --cal "$CAL" --index "$IDX" \
    --plan "$RUN/plan_1214_spark1m_2d_sauce.json" \
    --out "$SAUCE/experts" --dense-out "$SAUCE/dense" \
    --dense-k 5 --wqb-k 5 --woa-k 6 --head-k 6 --mtp-head-k 0 \
    >> "$RUN/logs/full_pass1_p${g}.log" 2>&1 &
  PIDS+=($!)
done
# The first part that fails ends the run: the others would only wait for its files.
for _ in "${PIDS[@]}"; do
  wait -n || {
    status=$?
    stop_parts "A Pass-1 part ended with status $status, stopping the others. See $RUN/logs/full_pass1_p*.log"
    exit "$status"
  }
done
trap - INT TERM

echo "[2/4] Encoding 1214 DSpark Drafter (mtp.0-2 dense K5/main_proj K6 + routed experts K3)..."
"$PY" -m myron.quant.encode_drafter_1214 \
  --gpu 0 --ckpt "$CKPT" --hcap "$HCAP" --scripts "$SCRIPTS" \
  --out-dir "$SAUCE/drafter" --expert-k 3 \
  > "$RUN/logs/drafter_1214.log" 2>&1

echo "[3/4] Assembling & TP=2 Rank-Blocking checkpoint..."
rm -rf "$RUN/assembled_base" "$RUN/assembled_d1" "$RUN/assembled_d2" "$FINAL_CKPT"
"$PY" "$SCRIPTS/p4_assemble.py" "$CKPT" "$SAUCE/experts" "$RUN/plan_1214_spark1m_2d_sauce.json" "$RUN/assembled_base" --dense "$SAUCE/dense" --no-hash
"$PY" "$SCRIPTS/p4_drafter_variant.py" "$RUN/assembled_base" "$SAUCE/drafter/mtp_dense_k5.safetensors" "$RUN/assembled_d1"
"$PY" "$SCRIPTS/p4_drafter_experts_variant.py" "$RUN/assembled_d1" "$SAUCE/drafter/mtp_experts_k3.safetensors" "$RUN/assembled_d2"
"$PY" "$SCRIPTS/convert_rankblock.py" "$RUN/assembled_d2" "$FINAL_CKPT" --tp 2
rm -rf "$RUN/assembled_base" "$RUN/assembled_d1" "$RUN/assembled_d2"
(cd "$FINAL_CKPT" && sha256sum $(ls -1 | grep -v '^MANIFEST\.sha256$') > MANIFEST.sha256)

echo "[4/4] Build & SHA-256 Manifest Complete: $FINAL_CKPT"
