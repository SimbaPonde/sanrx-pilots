#!/usr/bin/env bash
# Train the 13 networks used in the paper (~10 h on one T4 GPU; each run resumes after an interruption).
# Every run uses the same recipe; only the model, DMRS allocation and seed change.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=${CK:-checkpoints}
COMMON="--qam 16 --ici --speed 3 400 --snr -2 40 --steps 20000 --ch 64 --batch 64"
while read -r name model pil seed; do
  echo "==== $name"
  python -u train.py --model "$model" --pilots "$pil" --seed "$seed" $COMMON --out "$CK/$name.pt"
done <<'RUNS'
p_nrx_dense-c2      nrx     dense-c2   0
p_nrx_mid-c2        nrx     mid-c2     0
p_nrx_sparse-c2     nrx     sparse-c2  0
p_nrx_sparse-c4     nrx     sparse-c4  0
p_da_dense-c2       nrx-da  dense-c2   0
p_da_mid-c2         nrx-da  mid-c2     0
p_da_sparse-c2      nrx-da  sparse-c2  0
p_da_sparse-c4      nrx-da  sparse-c4  0
p_sada_mid-c2       sac-da  mid-c2     0
p_sada_sparse-c2    sac-da  sparse-c2  0
p_sada_sparse-c4    sac-da  sparse-c4  0
p_da_sparse-c4_s1   nrx-da  sparse-c4  1
p_sada_sparse-c4_s1 sac-da  sparse-c4  1
RUNS
