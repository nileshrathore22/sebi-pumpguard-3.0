# PumpGuard Benchmark Dataset Guidelines (`docs/DATASET.md`)

## 1. Overview
PumpGuard requires 15–20 confirmed SEBI enforcement cases to benchmark quantitative anomaly detection performance retrospectively. To uphold scientific integrity and prevent data fabrication, all rows in `data/benchmark/cases_template.csv` default to `verified=false`. The system will refuse to run an official evaluation without verified cases, though a `dry-run` mode is permitted on fixtures prefixed with `SYNTH_`.

---

## 2. Dataset Schema

Each entry in `data/benchmark/cases_template.csv` represents a confirmed pump-and-dump or circular trading manipulation episode investigated by SEBI:

| Column Name | Type | Description | Example |
|---|---|---|---|
| `case_id` | String (PK) | Unique identifier for the case | `SEBI_2023_001` or `SYNTH_PUMP_01` |
| `symbol` | String (FK) | NSE trading ticker formatted with `.NS` suffix | `XYZ.NS` |
| `window_start` | ISO Date (YYYY-MM-DD) | Start date of the manipulation/pump phase | `2023-01-15` |
| `window_end` | ISO Date (YYYY-MM-DD) | Peak / dump end date identified in SEBI order | `2023-03-20` |
| `order_reference` | String | Official SEBI Order Reference Number | `WTM/MB/ISD/12/2023` |
| `order_url` | String (URL) | Link to the primary SEBI order PDF/page | `https://www.sebi.gov.in/enforcement/...` |
| `description` | String | Brief factual synopsis of the scheme mechanics | `"Telegram channel pump with coordinated bulk deals"` |
| `label` | Integer (0 or 1) | Binary label (1 = anomalous pump, 0 = negative control) | `1` |
| `verified` | Boolean | Must be `true` for inclusion in official evaluation | `true` |
| `split` | String (`dev` or `test`) | Historical split tag for initial grouping | `dev` |

---

## 3. Human-in-the-Loop Verification Workflow

To populate verified cases:
1. Locate official SEBI final or interim orders on [sebi.gov.in Enforcement Orders](https://www.sebi.gov.in/enforcement/orders.html).
2. Look for keywords such as *"Pump and Dump"*, *"Telegram recommendation scam"*, *"Circular Trading"*, or *"Synchronized trades"*.
3. Note the scrip name and determine its NSE symbol (`SYMBOL.NS`).
4. Read the "Investigation Period" or "Impugned Period" to set `window_start` and `window_end`.
5. Enter the details into `data/benchmark/cases_template.csv` and set `verified=true`.
6. Run the validation command:
   ```bash
   python -m app.ingestion.benchmark_loader --validate
   ```
   The loader will verify date ordering, non-empty URLs, valid NSE ticker format, and print a readiness summary.

---

## 4. Matched Negative Controls

Negative controls are matched by:
- **Market Capitalization Band**: Small Cap / Micro Cap.
- **Sector**: Matched peer from the same industrial sector.
- **Time Window**: Same temporal window as the pump case, or an immediately preceding 12-month period with no abnormal regulatory filings or orders.
- **Label**: Set to `0` with `verified=true`.
