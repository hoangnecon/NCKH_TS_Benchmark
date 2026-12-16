# SAMformer Benchmark Workspace (`STU-004`)

- Contributor: `Phan Ngọc Anh Khôi` (`25DS013`)
- Model: `samformer`
- Upstream repository (`SPEC-010`): `https://github.com/romilbert/samformer` @ `71f10eaa696f2a098798779ee14b6ecd6b69bcd9`
- Assigned Git branch (on your fork): `bench/25DS013-samformer`

All commands below are run from the repository root on **Google Colab (1x Tesla T4)**.

## 0. Fork, Clone & Create Branch (Do Not Work on `main`)

1. Click **Fork** at `https://github.com/hoangnecon/NCKH_TS_Benchmark` to create your personal copy.
2. Clone your fork and create your assigned branch:
```bash
git clone https://github.com/<your-github-username>/NCKH_TS_Benchmark.git
cd NCKH_TS_Benchmark
git remote add upstream https://github.com/hoangnecon/NCKH_TS_Benchmark.git
git checkout -b bench/25DS013-samformer
git branch --show-current   # must print: bench/25DS013-samformer
```
3. Install the benchmark package (Colab keeps its pre-installed CUDA PyTorch) and the only extra dependency of the upstream PyTorch code:
```bash
pip install -e .
pip install tqdm
```
Do **not** `pip install -r baselines/SAMformer/requirements.txt`: that file pins TensorFlow 2.13 for the paper's Keras experiments and is not used by the PyTorch implementation benchmarked here.

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```bash
git clone https://github.com/romilbert/samformer baselines/SAMformer
git -C baselines/SAMformer checkout 71f10eaa696f2a098798779ee14b6ecd6b69bcd9
git -C baselines/SAMformer rev-parse HEAD   # must print the 40-char commit above
```
`baselines/` is gitignored and must never be committed. `run_benchmark.py` re-checks this commit before every session and refuses to run otherwise.

## 1b. Download and Verify Data (see `data/README.md`)

```bash
mkdir -p data
curl -fL -o data/ETTh1.csv "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTh1.csv"
```
Then verify SHA-256 against `data/data_manifest.json` with the verification snippet in `data/README.md` (section 2). The loader itself also verifies the checksum when `--manifest` is given (default). For `M2_full`, download the remaining 7 datasets with the commands in `data/README.md`.

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

Training protocol (`SPEC-009 §2`): `MSELoss`, FP32, upstream two-step **SAM** wrapper (`rho=0.5`) around **AdamW** (`lr=1e-3`, `weight_decay=1e-5`), max 20 epochs, early stopping `patience=5` on sample-weighted `val_mse`, `grad_clip=1.0`, locked batch size (`64` for ETT/Weather/MetroPT-3, `32` for Solar, `16` for Electricity), RevIN on, `hid_dim=16`.

```bash
# Optional but recommended on Colab: keep the best .pt weights on Google Drive (outside Git)
CKPT=/content/drive/MyDrive/04_25DS013_SAMformer/checkpoints

# M1_smoke: ETTh1 x H{96,336} x seeds{2026,2027,2028} = 6 runs
python students/25DS013_samformer/run_benchmark.py --milestone M1_smoke --ckpt_dir "$CKPT"

# M2_full: 8 datasets x H{96,336,720} x seeds{2026,2027,2028} = 72 runs
python students/25DS013_samformer/run_benchmark.py --milestone M2_full --ckpt_dir "$CKPT"

# Resume / subset (finished runs are skipped automatically)
python students/25DS013_samformer/run_benchmark.py --milestone M2_full --datasets weather solar --horizons 96 336 --seeds 2026

# Exploratory / debug run (exp_group=dev_25ds013, is_official=False)
python students/25DS013_samformer/run_benchmark.py --dev --datasets etth1 --horizons 96 --seeds 2026 --max_epochs 1
```

Each completed run writes the 5 required files under `experiments/baseline_v1/<dataset>/samformer/L96_H<H>_s<seed>/`.

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```bash
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model samformer --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/25DS013_samformer --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```

## 4. Commit, Push & Open Pull Request

```bash
git status   # verify only students/25DS013_samformer/ and experiments/baseline_v1/ are touched
git add students/25DS013_samformer/ experiments/baseline_v1/
git commit -m "feat(samformer): submit M1_smoke benchmark and REPORT.md"
git push -u origin bench/25DS013-samformer
```

Then open a Pull Request on GitHub from `<your-github-username>/NCKH_TS_Benchmark:bench/25DS013-samformer` into `hoangnecon/NCKH_TS_Benchmark:main`, and paste the PR URL into the shared Google Sheet Tracker.
