#!/usr/bin/env bash
# 3GPP CDL-A/D (350 km/h) and ray-traced Munich (120 km/h), simulated radar (Table IV, Fig. 4): ~5 h on a T4.
# Networks are the ones trained on the synthetic channel; nothing is retrained.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=${CK:-checkpoints}; TUNE=${TUNE:-results/synthetic}; OUT=${OUT:-runs/realistic}; mkdir -p "$OUT"
NETS=""
for n in p_nrx_dense-c2 p_nrx_mid-c2 p_nrx_sparse-c2 p_nrx_sparse-c4 p_da_dense-c2 p_da_mid-c2 p_da_sparse-c2 \
         p_da_sparse-c4 p_sada_mid-c2 p_sada_sparse-c2 p_sada_sparse-c4; do NETS="$NETS $CK/$n.pt"; done
BASE="--ckpt $NETS --switch-json $TUNE/switch_mid-c2.json $TUNE/switch_sparse-c2.json $TUNE/switch_sparse-c4.json \
      --dd-json $TUNE/dd_p3.json --qam 16 --rates 0.75 0.9 --slots 1000"
run() { [ -f "$OUT/$1_summary.csv" ] || python -u p3_eval.py $BASE ${@:2} --out "$OUT/$1"; }
for ch in cdl-a cdl-d; do
  run ${ch}_synth  --channel $ch --speeds 350 --errs 0 1
  run ${ch}_wide   --channel $ch --speeds 350 --radar wide --errs 10 20 30
  run ${ch}_inband --channel $ch --speeds 350 --radar inband --errs 30
done
for v in rt-los rt-nlos; do
  run ${v}_synth --channel $v --speeds 120 --errs 0 1
  run ${v}_bi    --channel $v --speeds 120 --radar wide-bi --errs 20 30
  run ${v}_bitrk --channel $v --speeds 120 --radar wide-bitrk --errs 30
done
