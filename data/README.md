# Datasets Acquisition, Checksums, and Preprocessing Reference

Raw dataset files are **gitignored** and must never be committed. Every contributor must download the exact upstream files below into `data/` and verify their SHA-256 checksums against [`data_manifest.json`](data_manifest.json) so that all four baseline models are evaluated on byte-identical inputs.

---

## 1. Official Upstream Sources and Verified Checksums (8/8 Core Datasets)

| Key | Target File | Rows ($T$) | Total / Numeric Cols ($C$) | Header & Time Col | Raw NaN Cells | Verified SHA-256 | Official Direct Source |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| `etth1` | `data/ETTh1.csv` | `17,420` | `8` / `7` | Yes (`date`) | `0` | `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066` | [`thuml/Time-Series-Library`](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTh1.csv) |
| `etth2` | `data/ETTh2.csv` | `17,420` | `8` / `7` | Yes (`date`) | `0` | `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b` | [`thuml/Time-Series-Library`](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTh2.csv) |
| `ettm1` | `data/ETTm1.csv` | `69,680` | `8` / `7` | Yes (`date`) | `0` | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` | [`thuml/Time-Series-Library`](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTm1.csv) |
| `ettm2` | `data/ETTm2.csv` | `69,680` | `8` / `7` | Yes (`date`) | `0` | `db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd` | [`thuml/Time-Series-Library`](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTm2.csv) |
| `weather` | `data/weather.csv` | `52,696` | `22` / `21` | Yes (`date`) | `0` | `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63` | [`thuml/Time-Series-Library`](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv) |
| `electricity` | `data/electricity.csv` | `26,304` | `322` / `321` | Yes (`date`) | `0` | `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad` | [`thuml/Time-Series-Library`](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/electricity/electricity.csv) |
| `metropt3` | `data/metropt3_5min.csv` | `17,809` | `7` / `6` | Yes (`timestamp`) | `18,282` | `fc65fdaeac4f2c0ae207091f499ffb8d7bfe6754b6f3faf12e4837f972c00c1b` | [`Real-TSF/TIME-ProcessedCSV`](https://huggingface.co/datasets/Real-TSF/TIME-ProcessedCSV/resolve/main/MetroPT-3/5T/item0.csv) |
| `solar` | `data/solar_AL.txt` | `52,560` | `137` / `137` | **No header** | `0` | `230327ef72d2abb387939d4a35d6fd34f1066071bc7c40ce7ecf5531a0122ac2` | [`laiguokun/multivariate-time-series-data`](https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/solar-energy/solar_AL.txt.gz) |

*(Notes: `ETTh1/2` and `ETTm1/2` from `thuml/Time-Series-Library` are byte-identical to `zhouhaoyi/ETDataset`. Decompressing `solar_AL.txt.gz` with `gzip -d` yields the exact SHA-256 above; an uncompressed direct mirror is also hosted at `pkr7098/time-series-forecasting-datasets/resolve/main/solar_AL.txt`. Do **not** manually resample raw 1 Hz UCI MetroPT-3 — always download the canonical 5-minute `Real-TSF/TIME-ProcessedCSV` file above.)*

---

## 2. Reproducible Download and SHA-256 Check Commands

### Linux / Google Colab T4 (Bash)

```bash
mkdir -p data

# M1_smoke (required first)
curl -fL -o data/ETTh1.csv "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTh1.csv"

# Remaining 7 datasets for M2_full
curl -fL -o data/ETTh2.csv "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTh2.csv"
curl -fL -o data/ETTm1.csv "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTm1.csv"
curl -fL -o data/ETTm2.csv "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTm2.csv"
curl -fL -o data/weather.csv "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv"
curl -fL -o data/electricity.csv "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/electricity/electricity.csv"
curl -fL -o data/metropt3_5min.csv "https://huggingface.co/datasets/Real-TSF/TIME-ProcessedCSV/resolve/main/MetroPT-3/5T/item0.csv"
curl -fL -o data/solar_AL.txt.gz "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/solar-energy/solar_AL.txt.gz"
gzip -df data/solar_AL.txt.gz
```

### Verify Downloaded Files Against `data_manifest.json` (Any OS, Bare Python)

```bash
python -c "
import hashlib, json
from pathlib import Path
m = json.loads(Path('data/data_manifest.json').read_text(encoding='utf-8'))['datasets']
for k, info in m.items():
    p = Path('data') / info['file_name']
    if not p.is_file():
        print(f'[MISSING] {k:11s} -> {p}')
        continue
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    ok = (sha == info['sha256'])
    print(f'[{\"PASS\" if ok else \"FAIL\"}]    {k:11s} -> {p.name} ({sha[:12]}...)')
"
```

---

## 3. Exact Reference Split Borders and Window Counts ($L = 96$)

Use this table to verify your `dataset_pipeline.py` outputs (`border1s`, `border2s`, `train_windows`, `val_windows`, `test_windows`) for every dataset before training (`SPEC-009 §1`):

| Key | Split Type | `border1s` ($L=96$) | `border2s` | Windows `(Tr, Va, Te)` $H=96$ | Windows `(Tr, Va, Te)` $H=336$ | Windows `(Tr, Va, Te)` $H=720$ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `etth1` | `ett_hour` | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | `(8449, 2785, 2785)` | `(8209, 2545, 2545)` | `(7825, 2161, 2161)` |
| `etth2` | `ett_hour` | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | `(8449, 2785, 2785)` | `(8209, 2545, 2545)` | `(7825, 2161, 2161)` |
| `ettm1` | `ett_minute` | `[0, 34464, 45984]` | `[34560, 46080, 57600]` | `(34369, 11425, 11425)` | `(34129, 11185, 11185)` | `(33745, 10801, 10801)` |
| `ettm2` | `ett_minute` | `[0, 34464, 45984]` | `[34560, 46080, 57600]` | `(34369, 11425, 11425)` | `(34129, 11185, 11185)` | `(33745, 10801, 10801)` |
| `weather` | `custom_70_10_20` | `[0, 36791, 42061]` | `[36887, 42157, 52696]` | `(36696, 5175, 10444)` | `(36456, 4935, 10204)` | `(36072, 4551, 9820)` |
| `electricity` | `custom_70_10_20` | `[0, 18316, 20948]` | `[18412, 21044, 26304]` | `(18221, 2537, 5165)` | `(17981, 2297, 4925)` | `(17597, 1913, 4541)` |
| `metropt3` | `custom_70_10_20` | `[0, 12370, 14152]` | `[12466, 14248, 17809]` | `(12275, 1687, 3466)` | `(12035, 1447, 3226)` | `(11651, 1063, 2842)` |
| `solar` | `custom_70_10_20` | `[0, 36696, 41952]` | `[36792, 42048, 52560]` | `(36601, 5161, 10417)` | `(36361, 4921, 10177)` | `(35977, 4537, 9793)` |

---

## 4. Dataset-Specific Loader and Preprocessing Notes

Read these implementation pitfalls carefully when writing `dataset_pipeline.py` (`SPEC-009 §1`):

1. **`metropt3_5min.csv` contains 18,282 real missing sensor cells** (`train=12,558`, `val=1,338`, `test=4,386`, due to real train air-compressor downtime):
   - **Never call `df.dropna()`** — dropping rows breaks the 5-minute timeline and changes `total_rows`, `border1s`, and `border2s`.
   - Count `nan_count_before_fill` **before** imputation (`18282`).
   - Impute causally and split-isolated at `train_end = border2s[0]`:
     - On `[0 : train_end]`: `ffill()` → `bfill()` bounded strictly inside `[0 : train_end]` → `0.0`.
     - On `[train_end : T]`: strictly causal `ffill()` seeded from the last imputed training row `arr[train_end - 1]` (fallback to training column means). **Never** apply `bfill()` across or inside validation/test splits.
   - Its time column is named `timestamp` (drop columns matching `{date, datetime, timestamp, time, unnamed: 0}` case-insensitively).
2. **`solar_AL.txt` has NO header row:**
   - Parse with `pd.read_csv(path, header=None)` (comma-separated, `52,560 × 137`).
   - Name columns canonically as `["ch_0", "ch_1", ..., "ch_136"]` in `data_provenance.json -> columns`.
3. **`weather.csv` column names:**
   - Read as UTF-8 and preserve original column order and names verbatim (do not rename or drop unit symbols such as `SWDR` / `PAR`).
4. **Train-only standardization and sliding windows:**
   - Fit `StandardScaler` (`ddof=0`) **only** on `[0 : border2s[0]]`; guard zero-variance columns (`scale_ == 0 -> 1.0`); transform the full series; cast to `float32`.
   - For split slice `S = scaled[border1 : border2]`, index `i in [0, len(S) - L - H]` yields `seq_x = S[i : i + L]` and `seq_y = S[i + L : i + L + H]` (zero `label_len` overlap).
5. **DataLoader & T4 VRAM rules:**
   - `val_loader` and `test_loader` **must** use `shuffle=False` and `drop_last=False`.
   - `train_loader` **must** use `shuffle=True`, `drop_last = (len(train_ds) >= batch_size)`, and `generator = make_torch_generator(seed)`.
   - Locked T4 batch sizes across all models: `batch_size=64` on `etth1`, `etth2`, `ettm1`, `ettm2`, `weather`, `metropt3`; **`batch_size=32`** on `solar` ($C=137$); **`batch_size=16`** on `electricity` ($C=321$). Log the exact value in `config.json -> hyperparams`.
6. **Do not modify `data_manifest.json`** in contributor pull requests.
