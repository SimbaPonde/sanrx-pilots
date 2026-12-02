#!/usr/bin/env bash
# Tune the classical DD baseline and the confidence switch on validation slots (no test slot is used).
# Outputs: $OUT/dd_p3.json and $OUT/switch_<allocation>.json. The files used in the paper are in results/synthetic/.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=${CK:-checkpoints}; OUT=${OUT:-runs/tuning}; mkdir -p "$OUT"
python -u tune_dd.py --pilots mid-c2 --qam 16 --ici --speeds 120 350 --snrs 12 15 18 21 24 30 --out "$OUT/dd_p3.json"
for pil in mid-c2 sparse-c2 sparse-c4; do
  python -u tune_switch.py --nrx "$CK/p_da_$pil.pt" --sa "$CK/p_sada_$pil.pt" --ici --speeds 120 350 \
      --snrs 9 12 15 18 21 24 --out "$OUT/switch_$pil.json"
done
