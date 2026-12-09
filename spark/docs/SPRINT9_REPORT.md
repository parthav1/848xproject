# Running the upstream SPARK example

SPARK completed the cream-cheese-in-basket task on all five initial states. This was the upstream LIBERO-PRO Object example with position perturbations. Its retry logic could read simulator success. The [strict Goal baseline](SPRINT10_REPORT.md) used a different protocol.

| Initial state | Success | Simulator steps | Wall time (s) |
|---:|:---:|---:|---:|
| 0 | Yes | 576 | 37.56 |
| 1 | Yes | 575 | 30.14 |
| 2 | Yes | 579 | 30.91 |
| 3 | Yes | 566 | 32.96 |
| 4 | Yes | 578 | 30.81 |

Each episode made three model calls and nine detections. Wrist verification chose candidate 5 of 8 in every state. The upstream scripted smoke test and the planner smoke test also passed. The released simulator uses robosuite through LIBERO-PRO. There was no standalone CaP-Bench runner in this release.

## Environment

| Component | Version or revision |
|---|---|
| SPARK | `7940daab808584e2a74176f7a15c1f1acd48bdb1` |
| LIBERO / LIBERO-PRO | `8f1084e3` / `eafdb809` |
| LIBERO-Pro data | `zhouxueyang/LIBERO-Pro` at `3a33dc4c` |
| SAM3 source / weights | `5eb25fb5` / `facebook/sam3` at `3c879f39` |
| Planner | `MIRALABS/Qwen3.8-27B-W4A16-AutoRound` at `a6754efc`, vLLM 0.30.0 |
| Simulator | Python 3.12.16, PyTorch 2.9.1+cu126, MuJoCo 3.4.0, robosuite 1.4.1, NumPy 2.3.5 |

The original run used two RTX A6000 48 GB GPUs. The planner occupied 17.71 GiB on one, and simulation and perception shared the other. The runner arguments were `object position 1 0 5 wvrb_or_ph_rgs`. [Setup and cluster runs](../REPRODUCE.md) | [Original job](../slurm/runs__spark_repro.sbatch)
