# How Few Pilots Does a High-Doppler Uplink Need?

Code, trained models and raw results for the paper
**"How Few Pilots Does a High-Doppler Uplink Need? Data-Aided Neural Receivers with Optional Sensing"**
(E. S. Ponde, Yeshiva University, 2026).

A convolutional neural receiver with a data-aided second pass runs a 350 km/h, 4-antenna, 16-QAM uplink on
**one DMRS symbol on every fourth subcarrier (1.8 % pilot overhead instead of 14.3 %)**, where classical
receivers and a plain neural receiver fail. An optional radar prior, blended in by a training-free confidence
switch, removes the remaining error floor at high code rates when the radar is accurate.

Every table and figure in the paper can be rebuilt from this repository in three ways, from cheapest to full:

| Level | What it checks | Time | Needs |
|---|---|---|---|
| 1. Tables and figures from the shipped CSVs | the paper's numbers follow from the raw results | seconds | CPU |
| 2. Spot check with the released checkpoints | the code and models give those raw results | ~2 min | CPU |
| 3. Full re-run: train, tune, evaluate | everything from scratch | about a day | one GPU (T4) |

## Install

```bash
git clone https://github.com/SimbaPonde/sanrx-pilots.git && cd sanrx-pilots
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps sionna==2.2.0        # 5G LDPC encoder/decoder (PyTorch); --no-deps avoids pulling TensorFlow
```

Published results: Kaggle T4 GPU image with Sionna 2.2.0. Spot check tested with Python 3.13, PyTorch 2.15 (CPU).

## 1. Rebuild the tables and figures (no GPU)

```bash
python reproduce/05_tables_figures.py
```

Reads `results/` and writes to `reproduce/out/`:

| Paper | File |
|---|---|
| Table III (SNR for 1 % BLER, synthetic channel) | `table_required_snr.csv/.tex` |
| Table IV (goodput on CDL and ray-traced channels) | `table_realistic.csv/.tex` |
| Fig. 2 (BLER at rate 9/10) | `fig_bler.pdf` |
| Fig. 3 (goodput with link adaptation) | `fig_goodput.pdf` |
| Fig. 4 (goodput vs DMRS overhead, realistic channels) | `fig_overhead_vs_goodput.pdf` |

It also prints every percentage quoted in the text.

## 2. Spot check with the released models (CPU, ~2 min)

Download `sanrx_checkpoints.zip` from the [Releases](../../releases) page and unzip it so that the `.pt` files
are in `checkpoints/`. Then:

```bash
python reproduce/verify.py
```

This re-evaluates the one-symbol receivers at 9 and 12 dB with fresh random slots and tests every receiver's
block error rate against the published CSV (two-proportion z-test, |z| < 3). Expected output ends in
`PASS: re-run agrees with the published results`.

## 3. Full re-run (GPU)

```bash
bash reproduce/01_train.sh            # 13 networks, ~11 h on a T4 (resumable)
bash reproduce/02_tune.sh             # DD baseline and switch thresholds on validation slots
bash reproduce/03_eval_synthetic.sh   # synthetic channel, 350 km/h, ~3.5 h   -> runs/synthetic
bash reproduce/04_eval_realistic.sh   # CDL-A/D and ray-traced Munich, ~5 h  -> runs/realistic
python reproduce/05_tables_figures.py --synthetic runs/synthetic --realistic runs/realistic
```

Set `CK=` to change the checkpoint folder. By default steps 3-4 use the tuned settings shipped in
`results/synthetic/` (the ones the paper used); point `TUNE=runs/tuning` at your own after step 2.
The Kaggle notebooks that produced the published results are in `reproduce/kaggle/`.

Evaluation is deterministic for a given device: each SNR point and batch uses a fixed random seed, and every
receiver sees the same slots. GPU and CPU random streams differ, so a re-run on other hardware matches the
published numbers up to Monte Carlo error (2000 slots per point on the synthetic channel, 1000 on the
realistic ones), which is what `verify.py` tests.

## What is simulated

- One 5G NR slot: 14 OFDM symbols x 72 subcarriers, 30 kHz, 3.5 GHz; single-antenna user, 4-antenna ULA base station.
- 16-QAM, 5G LDPC (Sionna, 20 BP iterations), one codeword per slot at rate 1/2, 3/4 or 9/10; goodput = k (1 - BLER),
  best rate per SNR.
- DMRS allocations (`--pilots`): `dense-c2` symbols {2,5,8,11}, `mid-c2` {2,11}, `sparse-c2` {2}, all comb 2
  (NR type-1 positions); `sparse-c4` = symbol 2, every fourth subcarrier (experimental, not an NR configuration).
- Channels: synthetic 2-6 path model (training and synthetic tests); 3GPP TR 38.901 CDL-A/D; Sionna RT paths from
  the Munich scene (`data/rt_munich.npz`, regenerate with `rt_dataset.py`, needs `sionna-rt` and a GPU).
- Doppler ICI as Gaussian noise of power sum |g|^2 (1 - sinc^2(nu/scs)) (`--ici`); not a time-domain simulation.
- Sensing: synthetic per-path errors scaled by `s`, or a simulated radar with Cramer-Rao-bound errors (`--radar wide|inband`,
  `wide-bi` = bistatic mapping in the ray-traced scene, `wide-bitrk` = with a tracked user).

## Code map

| File | Contents |
|---|---|
| `sa_nrx/config.py` | system parameters, DMRS allocations |
| `sa_nrx/link.py` | slot simulator, LS, sensing-parametric fit, sensing-LMMSE, tuned DD, MMSE detection |
| `sa_nrx/model.py` | NRx, DA-NRx (two-pass), SA-DA-NRx (trust gate + confidence) |
| `sa_nrx/coding.py` | 5G LDPC wrapper |
| `sa_nrx/channel.py`, `cdl_channel.py`, `rt_channel.py`, `scene.py`, `radar.py` | channels and sensing models |
| `train.py` | training (fresh random slots every step) |
| `tune_dd.py`, `tune_switch.py` | validation-only tuning of the DD baseline and switch threshold |
| `p3_eval.py` | coded BLER and goodput for every receiver and DMRS allocation |
| `eval_floor.py`, `evaluate.py` | model loading helpers and uncoded diagnostics |
| `results/synthetic`, `results/realistic` | raw CSVs and tuned settings behind every number in the paper |

## Model sizes

| Receiver | Parameters |
|---|---|
| NRx | 458 k |
| DA-NRx | 779 k |
| SA-DA-NRx | 787 k |
| Switch (runs SA-DA-NRx and DA-NRx) | 1.57 M |

## Citation

See `CITATION.cff`.

## Licence

MIT (code). The CDL tables follow 3GPP TR 38.901; the ray-traced paths were computed with Sionna RT
(Apache 2.0) on its bundled Munich scene.

AI tools (Claude, Anthropic) assisted in writing the code; the author ran all experiments.
