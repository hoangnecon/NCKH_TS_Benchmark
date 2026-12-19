---
id: STU-004
title: "SAMformer Baseline Benchmark Report (M2_full)"
category: student_report
status: submitted
student_id: 25DS013
student_name: "Phan Ngọc Anh Khôi"
model: samformer
exp_group: baseline_v1
milestone: M2_full
baseline_repo_url: https://github.com/romilbert/samformer
baseline_repo_commit: 71f10eaa696f2a098798779ee14b6ecd6b69bcd9
updated: "2026-12-19"
---

# SAMformer Baseline Benchmark Report (M2_full)

## 1. Setup and Source Code

- Upstream repository: `https://github.com/romilbert/samformer` at commit `71f10eaa696f2a098798779ee14b6ecd6b69bcd9` (full clone; `run_benchmark.py` checks `git rev-parse HEAD` before every session).
- Upstream components used: `SAMFormerArchitecture` (`samformer_pytorch/samformer/samformer.py`) and the two-step `SAM` wrapper (`samformer_pytorch/samformer/utils/sam.py`), imported directly from `baselines/SAMformer`; no upstream file was modified.
- Hardware and software: Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18.
- Hyperparameters: batch_size locked per dataset = 64 (ETT, Weather, MetroPT-3), 32 (Solar), 16 (Electricity); optimizer = AdamW (base) wrapped by SAM with rho=0.5 (non-adaptive), lr=0.001, weight_decay=1e-05, scheduler = none, max epochs = 20, patience = 5 on sample-weighted val_mse, grad_clip = 1.0, loss = MSE (z-scored targets), precision = fp32, revin = True, hid_dim = 16. Architecture: RevIN, one channel-wise attention layer, residual connection and one linear forecaster.
- Scope: 8 datasets x 3 horizons (96, 336, 720) x 3 seeds (2026, 2027, 2028) = 72 official runs with look-back L=96.
- Execution: official runs were executed from the following benchmark commits: `10e4463328ff` (git_dirty=false) for 57 runs; `963b82735a1f` (git_dirty=false) for 9 runs; `614a48a0ce12` (git_dirty=true) for 6 runs. `git_dirty` is computed by `git status --porcelain`, and `RunManager` creates the run directory and `run.log` inside the repository before recording it. The 57 M2 runs (all datasets except Solar) record `git_commit=10e4463328ff`, a local Colab commit that was never pushed; the Colab runtime was lost, so its diff is no longer available. Inference, not verified by a diff: the M2 notebook called `run_benchmark.py ... --out_root /content/m2_logs`, an argument that the runner at `963b827` does not have (its output root is fixed to `experiments/`), so `10e4463328ff` most likely added `--out_root` to `run_benchmark.py`; whether it changed anything else is unknown. The `git_commit` fields in the 57 `config.json` files were not edited. The 6 M1 runs (ETTh1, H=96 and H=336) were accepted in the M1 review and keep their original logs (`614a48a0ce12`, `git_dirty=true`). The 9 Solar runs were executed at upstream/main `963b82735a1ffc4e74ef6bec59b3735e6f546127` with the unmodified runner. Because that runner creates `run.log` inside the repository before it measures `git_dirty`, the directory `experiments/baseline_v1/solar/samformer/` was listed in the local, uncommitted `.git/info/exclude` (the only line in that file); no tracked file or code was changed, and the working tree was verified clean (0 changed files) before every run. This workaround has not yet been confirmed by the reviewer. All logs were then copied into `experiments/baseline_v1/`. Best weights were stored outside Git.

## 2. Dataset Implementation

- `dataset_pipeline.py` was written independently of `src/datasets`; only `src.datasets.registry` and `src.utils.seed` are imported from `src/`.
- Chronological split borders follow SPEC-009 (`ett_hour`, `ett_minute`, `custom_70_10_20`). Windows are listed as train-val-test counts for H=96 / H=336 / H=720.

| Dataset | C | Split policy | border1s | border2s | Windows (H=96 / 336 / 720) | Raw NaN before fill | File format |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| etth1 | 7 | ett_hour | [0, 8544, 11424] | [8640, 11520, 14400] | 8449-2785-2785 / 8209-2545-2545 / 7825-2161-2161 | 0 | CSV with header |
| etth2 | 7 | ett_hour | [0, 8544, 11424] | [8640, 11520, 14400] | 8449-2785-2785 / 8209-2545-2545 / 7825-2161-2161 | 0 | CSV with header |
| ettm1 | 7 | ett_minute | [0, 34464, 45984] | [34560, 46080, 57600] | 34369-11425-11425 / 34129-11185-11185 / 33745-10801-10801 | 0 | CSV with header |
| ettm2 | 7 | ett_minute | [0, 34464, 45984] | [34560, 46080, 57600] | 34369-11425-11425 / 34129-11185-11185 / 33745-10801-10801 | 0 | CSV with header |
| weather | 21 | custom_70_10_20 | [0, 36791, 42061] | [36887, 42157, 52696] | 36696-5175-10444 / 36456-4935-10204 / 36072-4551-9820 | 0 | CSV with header |
| electricity | 321 | custom_70_10_20 | [0, 18316, 20948] | [18412, 21044, 26304] | 18221-2537-5165 / 17981-2297-4925 / 17597-1913-4541 | 0 | CSV with header |
| metropt3 | 6 | custom_70_10_20 | [0, 12370, 14152] | [12466, 14248, 17809] | 12275-1687-3466 / 12035-1447-3226 / 11651-1063-2842 | 18,282 | CSV with header |
| solar | 137 | custom_70_10_20 | [0, 36696, 41952] | [36792, 42048, 52560] | 36601-5161-10417 / 36361-4921-10177 / 35977-4537-9793 | 0 | headerless TXT (ch_0..ch_136) |

- Missing values: raw NaN counts before imputation are metropt3: 18,282. The pipeline never drops rows: infinities become NaN, the train slice is filled with ffill, then bounded bfill, then 0.0, and the validation/test slices use causal forward fill seeded from the last imputed training row (no backward fill across splits).
- Scaling: `StandardScaler` (ddof=0) fitted only on the training rows, zero-variance guard, float32 output. Loaders: train `shuffle=True` with a seeded `torch.Generator` and `drop_last=(len(train_ds) >= batch_size)`; validation/test `shuffle=False`, `drop_last=False`, `num_workers=0`.
- Data integrity: every run recorded the data file SHA-256 and checked it against `data/data_manifest.json` (`manifest_verified=true` in `data_provenance.json` for 8/8 datasets); the first 12 hex digits are listed in Section 3.
- Self-check: `scripts/validate_and_aggregate.py --strict` and `scripts/check_submission_format.py --milestone M2_full --strict` were run before opening the pull request.

## 3. Quantitative Results (mean ± std over 3 seeds)

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| etth1 | 96 | 96 | 0.3874 ± 0.0005 | 0.3966 ± 0.0008 | 3/3 | f18de3ad269c |
| etth1 | 96 | 336 | 0.4765 ± 0.0009 | 0.4450 ± 0.0005 | 3/3 | f18de3ad269c |
| etth1 | 96 | 720 | 0.4820 ± 0.0010 | 0.4717 ± 0.0011 | 3/3 | f18de3ad269c |
| etth2 | 96 | 96 | 0.2899 ± 0.0004 | 0.3394 ± 0.0006 | 3/3 | a3dc2c597b92 |
| etth2 | 96 | 336 | 0.4229 ± 0.0012 | 0.4337 ± 0.0009 | 3/3 | a3dc2c597b92 |
| etth2 | 96 | 720 | 0.4351 ± 0.0019 | 0.4494 ± 0.0012 | 3/3 | a3dc2c597b92 |
| ettm1 | 96 | 96 | 0.3505 ± 0.0048 | 0.3744 ± 0.0033 | 3/3 | 6ce1759b1a18 |
| ettm1 | 96 | 336 | 0.4134 ± 0.0010 | 0.4074 ± 0.0015 | 3/3 | 6ce1759b1a18 |
| ettm1 | 96 | 720 | 0.4771 ± 0.0019 | 0.4409 ± 0.0018 | 3/3 | 6ce1759b1a18 |
| ettm2 | 96 | 96 | 0.1822 ± 0.0005 | 0.2652 ± 0.0001 | 3/3 | db973ca252c6 |
| ettm2 | 96 | 336 | 0.3068 ± 0.0003 | 0.3423 ± 0.0003 | 3/3 | db973ca252c6 |
| ettm2 | 96 | 720 | 0.4060 ± 0.0002 | 0.3972 ± 0.0003 | 3/3 | db973ca252c6 |
| weather | 96 | 96 | 0.1925 ± 0.0011 | 0.2331 ± 0.0008 | 3/3 | 34ee981d0731 |
| weather | 96 | 336 | 0.2873 ± 0.0003 | 0.3040 ± 0.0003 | 3/3 | 34ee981d0731 |
| weather | 96 | 720 | 0.3598 ± 0.0008 | 0.3502 ± 0.0004 | 3/3 | 34ee981d0731 |
| electricity | 96 | 96 | 0.1956 ± 0.0031 | 0.2751 ± 0.0010 | 3/3 | 7e45845d54c5 |
| electricity | 96 | 336 | 0.2126 ± 0.0008 | 0.2941 ± 0.0005 | 3/3 | 7e45845d54c5 |
| electricity | 96 | 720 | 0.2546 ± 0.0007 | 0.3274 ± 0.0002 | 3/3 | 7e45845d54c5 |
| metropt3 | 96 | 96 | 0.7591 ± 0.0029 | 0.6640 ± 0.0033 | 3/3 | fc65fdaeac4f |
| metropt3 | 96 | 336 | 0.7835 ± 0.0049 | 0.6808 ± 0.0019 | 3/3 | fc65fdaeac4f |
| metropt3 | 96 | 720 | 0.8037 ± 0.0012 | 0.6929 ± 0.0019 | 3/3 | fc65fdaeac4f |
| solar | 96 | 96 | 0.2768 ± 0.0047 | 0.3136 ± 0.0082 | 3/3 | 230327ef72d2 |
| solar | 96 | 336 | 0.3537 ± 0.0038 | 0.3488 ± 0.0070 | 3/3 | 230327ef72d2 |
| solar | 96 | 720 | 0.3559 ± 0.0080 | 0.3462 ± 0.0020 | 3/3 | 230327ef72d2 |

Standard deviation is the sample standard deviation (n-1) over the three seeds, as computed by the repository aggregator.

## 4. Measured Compute Cost

Measured on a single Tesla T4; values are averaged over the three seeds. `Peak VRAM` is `torch.cuda.max_memory_allocated`, `Train` is the median epoch time after one warm-up epoch (one SAM epoch performs two forward/backward passes per batch), and `Infer` is the mean test-batch latency after one warm-up batch.

| Dataset | L | H | Batch Size | Params | MACs (batch of 1) | Peak VRAM (MB) | Train (s/epoch) | Infer (ms/batch) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| etth1 | 96 | 96 | 64 | 21,742 | 156,016 | 19.9 | 1.11 | 0.95 |
| etth1 | 96 | 336 | 64 | 45,022 | 317,296 | 23.6 | 1.06 | 0.82 |
| etth1 | 96 | 720 | 64 | 82,270 | 575,344 | 31.5 | 1.06 | 1.14 |
| etth2 | 96 | 96 | 64 | 21,742 | 156,016 | 19.9 | 1.10 | 0.92 |
| etth2 | 96 | 336 | 64 | 45,022 | 317,296 | 23.6 | 1.08 | 0.80 |
| etth2 | 96 | 720 | 64 | 82,270 | 575,344 | 30.8 | 1.10 | 1.03 |
| ettm1 | 96 | 96 | 64 | 21,742 | 156,016 | 19.9 | 4.75 | 0.79 |
| ettm1 | 96 | 336 | 64 | 45,022 | 317,296 | 23.6 | 4.71 | 0.81 |
| ettm1 | 96 | 720 | 64 | 82,270 | 575,344 | 30.8 | 4.81 | 1.06 |
| ettm2 | 96 | 96 | 64 | 21,742 | 156,016 | 19.9 | 4.69 | 0.82 |
| ettm2 | 96 | 336 | 64 | 45,022 | 317,296 | 23.6 | 4.71 | 0.92 |
| ettm2 | 96 | 720 | 64 | 82,270 | 575,344 | 30.8 | 4.80 | 1.03 |
| weather | 96 | 96 | 64 | 21,770 | 500,976 | 25.1 | 4.94 | 0.92 |
| weather | 96 | 336 | 64 | 45,050 | 984,816 | 37.1 | 5.27 | 1.27 |
| weather | 96 | 720 | 64 | 82,298 | 1,758,960 | 57.1 | 5.61 | 1.43 |
| electricity | 96 | 96 | 16 | 22,370 | 18,443,376 | 50.4 | 11.31 | 1.54 |
| electricity | 96 | 336 | 16 | 45,650 | 25,839,216 | 98.1 | 13.81 | 2.17 |
| electricity | 96 | 720 | 16 | 82,898 | 37,672,560 | 169.3 | 19.71 | 2.90 |
| metropt3 | 96 | 96 | 64 | 21,740 | 133,056 | 19.6 | 1.52 | 0.99 |
| metropt3 | 96 | 336 | 64 | 45,020 | 271,296 | 22.6 | 1.57 | 0.89 |
| metropt3 | 96 | 720 | 64 | 82,268 | 492,480 | 29.4 | 1.54 | 1.03 |
| solar | 96 | 96 | 32 | 22,002 | 5,048,176 | 45.8 | 10.95 | 1.28 |
| solar | 96 | 336 | 32 | 45,282 | 8,204,656 | 83.1 | 12.91 | 1.71 |
| solar | 96 | 720 | 32 | 82,530 | 13,255,024 | 148.2 | 17.36 | 2.35 |

## 5. Implementation Notes, Convergence and Failure Cases

- Adaptation to the benchmark protocol: the upstream demo trains with Adam as the SAM base optimizer, 100 epochs, batch size 256 and look-back 512 on its own ETTh1 split. This benchmark prescribes AdamW as the base optimizer, at most 20 epochs with early stopping (patience 5), a locked batch size per dataset and look-back 96, so absolute numbers are not directly comparable to the upstream demo. The SAM wrapper (rho=0.5, the upstream demo default) is kept as required by SPEC-009.
- Gradient clipping (max-norm 1.0) is applied after the backward pass of both SAM steps; the logged `train_loss` is the loss of the first (unperturbed) pass. The adapter only transposes between [B, L, C] and the upstream channel-first layout [B, C, L]. The upstream `requirements.txt` (TensorFlow pins for the paper's Keras code) was not installed; only `tqdm` was added.
- Convergence summary (all runs of a dataset; epochs run and best epoch are reported as min / median / max):

| Dataset | Runs | Early-stopped | Epochs run | Best epoch |
| :--- | :---: | :---: | :---: | :---: |
| etth1 | 9 | 6 | 11 / 14 / 20 | 6 / 9 / 19 |
| etth2 | 9 | 8 | 7 / 11 / 20 | 2 / 6 / 19 |
| ettm1 | 9 | 9 | 7 / 12 / 15 | 2 / 7 / 10 |
| ettm2 | 9 | 8 | 13 / 16 / 20 | 8 / 11 / 17 |
| weather | 9 | 7 | 8 / 13 / 20 | 3 / 8 / 17 |
| electricity | 9 | 7 | 10 / 14 / 20 | 5 / 9 / 19 |
| metropt3 | 9 | 8 | 11 / 15 / 20 | 6 / 10 / 19 |
| solar | 9 | 3 | 14 / 20 / 20 | 9 / 17 / 20 |

  Early stopping triggered in 56 of 72 runs; the others used the full 20-epoch budget.
- Diagnostics from `per_channel`, `horizon_profile` and `error_quantiles` (seed-averaged; channel MSE on z-scored data; `Q4/Q1` is the ratio of the error in the last to the first quarter of the horizon; `p90/p50` is the ratio of the 90th to the 50th percentile of per-window test MSE; `|err| p99` is the 99th percentile of the absolute error):

| Dataset | H | Worst channel (MSE) | Best channel (MSE) | Q4/Q1 | Window p90/p50 | abs err p99 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| etth1 | 96 | MUFL (0.831) | OT (0.056) | 1.41 | 1.75 | 2.52 |
| etth1 | 720 | MUFL (0.962) | OT (0.101) | 1.35 | 1.38 | 2.60 |
| etth2 | 96 | MULL (0.719) | LULL (0.010) | 2.13 | 3.83 | 1.98 |
| etth2 | 720 | MULL (0.845) | LULL (0.021) | 1.89 | 1.68 | 2.10 |
| ettm1 | 96 | MUFL (0.708) | OT (0.033) | 1.43 | 2.45 | 2.32 |
| ettm1 | 720 | MUFL (1.023) | OT (0.082) | 1.52 | 2.01 | 2.79 |
| ettm2 | 96 | MULL (0.434) | LULL (0.006) | 2.11 | 4.52 | 1.64 |
| ettm2 | 720 | MULL (1.025) | LULL (0.013) | 2.18 | 3.31 | 2.29 |
| weather | 96 | raining (s) (1.186) | wv (m/s) (0.001) | 2.04 | 2.89 | 1.58 |
| weather | 720 | p (mbar) (1.310) | wv (m/s) (0.001) | 1.99 | 2.07 | 2.08 |
| electricity | 96 | 83† (1.308) | 182† (0.000) | 1.10 | 1.53 | 1.72 |
| electricity | 720 | 6† (1.349) | 182† (0.000) | 1.71 | 1.34 | 1.86 |
| metropt3 | 96 | Motor_current (1.033) | TP3 (0.397) | 1.42 | 1.73 | 2.54 |
| metropt3 | 720 | Motor_current (1.202) | TP3 (0.397) | 1.03 | 1.27 | 2.60 |
| solar | 96 | ch_76† (0.353) | ch_0† (0.221) | 1.06 | 4.23 | 2.01 |
| solar | 720 | ch_14† (0.453) | ch_0† (0.276) | 1.10 | 1.72 | 2.13 |

- † Channel names marked with a dagger come from the per-seed `worst_5` / `best_5` lists, because the full per-channel map is stored only for datasets with C <= 32 (here Electricity and Solar); the value is averaged over the seeds in which the channel appears in the list.
- Observations from the tables above: the ratio of test MSE at H=720 to H=96 per dataset is etth1 1.24, etth2 1.50, ettm1 1.36, ettm2 2.23, weather 1.87, electricity 1.30, metropt3 1.06, solar 1.29. At H=96 the lowest MSE is on ettm2 (0.1822) and the highest on metropt3 (0.7591). The largest seed-to-seed standard deviation of test MSE is 0.0080 (solar, H=720). These are descriptive facts; the causes were not isolated.
- Comparison with the published ETTh1 results (SAMformer paper, ICML 2024 (Proceedings of the 41st International Conference on Machine Learning, PMLR 235; arXiv:2402.10198); look-back 512): MSE from Table 1 is 0.381 ± 0.003 (H=96), 0.423 ± 0.001 (H=336) and 0.427 ± 0.002 (H=720); MAE from Table 6 (Appendix B.1) is 0.402 ± 0.001 (H=96), 0.425 ± 0.000 (H=336) and 0.449 ± 0.002 (H=720). Our results at look-back 96 are MSE 0.3874 / 0.4765 / 0.4820 and MAE 0.3966 / 0.4450 / 0.4717. Because look-back, optimizer settings, epochs, batch size, number of seeds and data pipeline differ, this is not a like-for-like comparison, and the causes of the differences were not isolated.
- Failed or out-of-memory official runs: none were recorded. One earlier Solar attempt was discarded because its logs were incomplete and recorded `git_dirty=true`; all 9 Solar runs were executed again from scratch and only the rerun is reported. Its numbers matched the rerun to every printed digit, consistent with deterministic training on the T4. Control check: ETTh1 H=720 seed 2026 was re-run at `963b827` (`--dev`, T4) and compared with the original M2 run at `10e4463328ff`: `test_mse` (0.48240719558236556), `test_mae`, `best_epoch` (18) and `epochs_ran` (20) are identical, all 20 epochs of `epoch_history` are identical, and `config.json` differs only in identifier fields (run_id, exp_group, is_official, tags, created_at_utc, git_commit, git_dirty). This covers one dataset, one horizon and one seed only, so it does not prove equivalence for all 57 runs. Logs and best weights of the Solar runs were downloaded from Colab and uploaded manually to the shared Drive folder (writing through the Drive shortcut did not persist); the Solar checkpoints previously on Drive were overwritten. Commit provenance: the 57 official M2 runs other than Solar recorded git_commit=10e4463328ff, a local Colab commit (never pushed, because the runtime was lost) made on top of upstream main that only changed students/25DS013_samformer/run_benchmark.py: it added the --out_root option, a Tesla T4 check and a guard that --ckpt_dir lies outside the repository; no change was made to dataset_pipeline.py, model_adapter.py, the hyperparameters or the training logic. A control run (ETTh1, H=720, seed 2026) at upstream main reproduced the logged test MSE exactly. An earlier attempt at the Solar runs was interrupted by a Colab disconnection before its logs were saved; all 9 Solar runs were therefore re-run from scratch at the upstream main commit listed in Section 1, and their checkpoints overwrote the earlier Solar files on the shared Drive. The nine Solar checkpoints were re-evaluated and reproduce the logged test MSE and MAE (tolerance 1e-5). For reference, the paper (Appendix A.1 and Table 4) trains SAMformer with Adam, batch size 32, up to 300 epochs with early stopping (patience 5), a cosine annealing scheduler, look-back 512, 5 seeds and a per-dataset, per-horizon SAM radius rho (ETTh1: 0.5, 0.6, 0.9 and 0.9 for H=96, 192, 336 and 720), whereas this benchmark uses AdamW as the base optimizer, batch size 64, at most 20 epochs, no scheduler, look-back 96, 3 seeds and a fixed rho=0.5.
