# PatchTST Benchmark Workspace (`STU-001`)

- Contributor: `Phan Khánh Hưng` (`25DS010`, `hungpk.25ds@vku.udn.vn`)
- Model: `patchtst`
- Upstream repository (`SPEC-010`): `https://github.com/yuqinie98/PatchTST` @ `204c21efe0b39603ad6e2ca640ef5896646ab1a9`
- Assigned Git branch (on your fork): `bench/25DS010-patchtst`
- Personal Google Drive workspace (`01_25DS010_PatchTST`): `https://drive.google.com/drive/folders/1DDCMY1vTi4YPr1on1p2sqooftz4HBj_N`

## 0. Fork, Clone & Create Branch (Do Not Work on `main`)

1. Click **Fork** at `https://github.com/hoangnecon/NCKH_TS_Benchmark` to create your personal copy.
2. Clone your fork and create your assigned branch:
```bash
git clone https://github.com/<your-github-username>/NCKH_TS_Benchmark.git
cd NCKH_TS_Benchmark
git remote add upstream https://github.com/hoangnecon/NCKH_TS_Benchmark.git
git checkout -b bench/25DS010-patchtst
git branch --show-current   # must print: bench/25DS010-patchtst
```
3. Install the repository package in editable mode (preserving Colab's CUDA PyTorch):
```bash
pip install -e .
```

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```bash
git clone https://github.com/yuqinie98/PatchTST baselines/PatchTST
git -C baselines/PatchTST checkout 204c21efe0b39603ad6e2ca640ef5896646ab1a9
git -C baselines/PatchTST rev-parse HEAD
# Expected: 204c21efe0b39603ad6e2ca640ef5896646ab1a9
```

## 2. Download Datasets & Verify SHA-256

Download canonical datasets following `data/README.md` and verify their SHA-256 checksums against the locked `data/data_manifest.json`:
- `M1_smoke`: `ETTh1.csv` (`etth1`).
- `M2_full`: `etth1`, `etth2`, `ettm1`, `ettm2`, `weather`, `electricity`, `metropt3`, `solar`.
- Raw dataset files must remain gitignored and must never be committed.

```bash
mkdir -p data
curl -fL -o data/ETTh1.csv "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTh1.csv"
```

## 3. Google Drive Workspace Layout (`01_25DS010_PatchTST/`)

Keep **only** the 4 canonical top-level entries inside `01_25DS010_PatchTST/` (matching the approved `03_25DS026_ModernTCN/` layout):
```text
01_25DS010_PatchTST/
├── 25DS010_PatchTST_Benchmark.ipynb
├── DEBUG_NOTES.md
├── backups/
│   ├── baseline_v1/<dataset>/patchtst/L96_H<H>_s<seed>/{config.json,data_provenance.json,epoch_history.jsonl,metrics.json,run.log}
│   └── dev_25ds010/<dataset>/patchtst/L96_H<H>_s<seed>/{config.json,data_provenance.json,epoch_history.jsonl,metrics.json,run.log}
└── checkpoints/
    └── <exp_group>__<dataset>__patchtst__L96_H<H>__s<seed>.pt
```
- Always run `RunManager` on local disk (`--out_root experiments`) and mirror completed run directories to Drive via `--backup_root "$DRIVE_ROOT/backups"` (avoids Google Drive atomic-rename `FileNotFoundError`).
- Always invoke Python with **`python -B`** (`PYTHONDONTWRITEBYTECODE=1`) so `__pycache__` files never dirty `git status` (`git_dirty=False`).
- Never store `.pt` checkpoints under `experiments/`.

## 4. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```bash
# Google Drive workspace
DRIVE_ROOT="/content/drive/MyDrive/01_25DS010_PatchTST"

# Optional quick debug check (non-official, dev_25ds010)
python -B students/25DS010_patchtst/run_benchmark.py \
  --dev \
  --data_dir data \
  --out_root experiments \
  --manifest data/data_manifest.json \
  --datasets etth1 \
  --horizons 96 \
  --seeds 2026 \
  --max_epochs 1 \
  --max_train_batches 2 \
  --checkpoint_dir "$DRIVE_ROOT/checkpoints" \
  --backup_root "$DRIVE_ROOT/backups"

# Official M1_smoke (6 runs: etth1, L=96, H in {96, 336}, seeds in {2026, 2027, 2028})
python -B students/25DS010_patchtst/run_benchmark.py \
  --data_dir data \
  --out_root experiments \
  --manifest data/data_manifest.json \
  --exp_group baseline_v1 \
  --milestone M1_smoke \
  --device cuda \
  --checkpoint_dir "$DRIVE_ROOT/checkpoints" \
  --backup_root "$DRIVE_ROOT/backups" \
  --update_report

# Official M2_full (72 runs: 8 core datasets x H in {96, 336, 720} x 3 seeds)
python -B students/25DS010_patchtst/run_benchmark.py \
  --data_dir data \
  --out_root experiments \
  --manifest data/data_manifest.json \
  --exp_group baseline_v1 \
  --milestone M2_full \
  --device cuda \
  --checkpoint_dir "$DRIVE_ROOT/checkpoints" \
  --backup_root "$DRIVE_ROOT/backups" \
  --update_report
```
- Locked T4 batch sizes (`64` ETT/Weather/MetroPT-3, `32` solar, `16` electricity) are enforced automatically per dataset.
- `--checkpoint_dir` stores flat `.pt` files named `<run_id>.pt` (`<exp_group>__<dataset>__patchtst__L96_H<H>__s<seed>.pt`) strictly outside Git.
- `--backup_root` mirrors each completed 5-file run directory to `backups/<exp_group>/<dataset>/patchtst/L96_H<H>_s<seed>/`.
- `--update_report` validates all official milestone runs and populates `students/25DS010_patchtst/REPORT.md` with `status: submitted`. You can also regenerate `REPORT.md` independently with `--report_only`.
- Model architecture flags (`--patch_len`, `--stride`, `--e_layers`, `--n_heads`, `--d_model`, `--d_ff`, `--dropout`, `--fc_dropout`, `--head_dropout`, `--no_revin`, `--affine`, `--subtract_last`, `--decomposition`, `--kernel_size`, `--individual`) default to the approved PatchTST ETTh1 paper configuration (`patch_len=16, stride=8, e_layers=3, n_heads=4, d_model=16, d_ff=128, dropout=0.3, fc_dropout=0.3, head_dropout=0.0, revin=True`).

## 5. Self-Check Logs and Submission

With the six approved M1 logs and the 66 new M2 logs restored under `experiments/baseline_v1/`, regenerate the M2 report without retraining. Keep the M1 logs unchanged.

```bash
python -B -m unittest tests/test_public_ssot.py
python -B students/25DS010_patchtst/run_benchmark.py --report_only --milestone M2_full --manifest data/data_manifest.json
python -B scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model patchtst --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python -B scripts/check_submission_format.py --student_dir students/25DS010_patchtst --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M2_full --strict
```

## 6. Commit, Push & Open Pull Request

```bash
git status   # verify only students/25DS010_patchtst/ and experiments/baseline_v1/ are touched
git add students/25DS010_patchtst/ experiments/baseline_v1/*/patchtst/
git commit -m "feat(patchtst): submit M2_full benchmark and REPORT.md"
git push -u origin bench/25DS010-patchtst
```

Then open a Pull Request on GitHub from `<your-github-username>/NCKH_TS_Benchmark:bench/25DS010-patchtst` into `hoangnecon/NCKH_TS_Benchmark:main`, and paste both the PR URL and Drive folder URL (`01_25DS010_PatchTST`) into the shared Google Sheet Tracker (`02_MASTER_TASKS` & `05_STU001_PatchTST`).
