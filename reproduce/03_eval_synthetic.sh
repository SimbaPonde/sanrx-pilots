#!/usr/bin/env bash
# Synthetic channel, 350 km/h (Tables III, Figs. 2-3): ~3.5 h on a T4.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=${CK:-checkpoints}; TUNE=${TUNE:-results/synthetic}; OUT=${OUT:-runs/synthetic}; mkdir -p "$OUT"
SW="$TUNE/switch_mid-c2.json $TUNE/switch_sparse-c2.json $TUNE/switch_sparse-c4.json"
NETS=""
for n in p_nrx_dense-c2 p_nrx_mid-c2 p_nrx_sparse-c2 p_nrx_sparse-c4 p_da_dense-c2 p_da_mid-c2 p_da_sparse-c2 \
         p_da_sparse-c4 p_sada_mid-c2 p_sada_sparse-c2 p_sada_sparse-c4; do NETS="$NETS $CK/$n.pt"; done
python -u p3_eval.py --ckpt $NETS --switch-json $SW --dd-json "$TUNE/dd_p3.json" --qam 16 --speeds 350 \
    --errs 0 0.5 1 2 --rates 0.5 0.75 0.9 --slots 2000 --out "$OUT/p2"
# second training seed of the one-symbol models
python -u p3_eval.py --ckpt "$CK/p_da_sparse-c4_s1.pt" "$CK/p_sada_sparse-c4_s1.pt" --switch-json "$TUNE/switch_sparse-c4.json" \
    --dd-json "$TUNE/dd_p3.json" --seed 1 --qam 16 --speeds 350 --errs 0 1 --rates 0.75 0.9 --slots 2000 --out "$OUT/p2s1"
