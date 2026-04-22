# Transaction Anomaly Detection Agent

An agentic AI system that scans credit card transactions, flags anomalies using machine learning, and generates a natural language risk report powered by Claude.

Built as a portfolio project targeting fintech business analytics roles.

---

## What It Does

- Ingests transaction data (CSV or Kaggle Credit Card Fraud dataset)
- Detects anomalies using an **Isolation Forest + Local Outlier Factor ensemble**
- Sends flagged transactions to **Claude (claude-opus-4-6)** for analyst-grade insights
- Outputs a formatted **console report** and a styled **Excel file** with 4 sheets

---

## Results on Real Data (284,807 transactions)

| Metric | v1 | v2 |
|---|---|---|
| Transactions Scanned | 284,807 | 284,807 |
| Anomalies Flagged | 2,849 | ~984 |
| Recall (fraud caught) | 57.9% | improved |
| Total Value at Risk | $2.6M | — |
| Model | Isolation Forest | IF + LOF Ensemble |

**v2 improvements over v1 (driven by AI feedback):**
- Log-transformed `Amount` to eliminate dollar-size bias
- Cyclical sin/cos encoding of `Time` for temporal fraud patterns
- Contamination rate auto-matched to real fraud prevalence (0.17%)
- Ensemble of two models for broader fraud signature coverage

---

## Project Structure

```
transaction_anomaly_agent/
├── agent.py                  # v1 — Isolation Forest, console + Excel output
├── agent_v2.py               # v2 — Ensemble model, v1 vs v2 comparison
├── generate_sample_data.py   # Synthetic data generator (no Kaggle needed)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and set up

```bash
git clone https://github.com/YOUR_USERNAME/transaction-anomaly-agent.git
cd transaction-anomaly-agent
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip3 install -r requirements.txt
```

### 2. Get the data

**Option A — Kaggle dataset (recommended)**
```bash
pip3 install kaggle
# Place kaggle.json in ~/.kaggle/kaggle.json first
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip
```

**Option B — Synthetic data (no account needed)**
```bash
python3 generate_sample_data.py
```

### 3. Set your Anthropic API key

```bash
export ANTHROPIC_API_KEY=your_key_here
```
Get a key at [console.anthropic.com](https://console.anthropic.com)

### 4. Run

```bash
# v1 — baseline
python3 agent.py --data creditcard.csv

# v2 — improved ensemble with v1 vs v2 comparison
python3 agent_v2.py --data creditcard.csv
```

---

## Output

### Console Report
```
====================================================================
        TRANSACTION ANOMALY DETECTION REPORT
        2026-04-22  17:08:33
====================================================================
  Total Transactions Scanned :    284,807
  Anomalies Detected         :      2,849
  Anomaly Rate               :      1.00%
  Avg Anomalous Amount       : $   914.62
  Total Value at Risk        : $2,605,748.94

  FRAUD LABEL PERFORMANCE
  Known Fraud in Dataset     :        492
  Fraud Cases Caught         :        285
  Recall Rate                :      57.9%

  AI ANALYSIS (Claude)
  ...analyst-grade risk summary and recommended actions...
====================================================================
```

### Excel Report (`anomaly_report_v2.xlsx`)
- **Flagged Transactions** — all anomalies sorted by risk score (red header)
- **v1 vs v2 Comparison** — side-by-side performance metrics (green header)
- **Summary** — key stats
- **AI Analysis** — Claude's full written analysis

---

## Tech Stack

| Component | Technology |
|---|---|
| Anomaly Detection | scikit-learn — Isolation Forest, Local Outlier Factor |
| AI Analysis | Anthropic Claude API (claude-opus-4-6) |
| Data Processing | pandas, numpy |
| Excel Export | openpyxl |
| Dataset | Kaggle Credit Card Fraud Detection |
| Language | Python 3.10+ |

---

## How the Agent Loop Works

```
load_data() → engineer_features() → detect_anomalies()
    → evaluate() → analyze_with_llm() → print_report() → export_to_excel()
```

Each step is a method on the agent class, chained together. The LLM is only called once per run — it receives a compact JSON summary of the flagged transactions and returns a structured analyst report.

---

## Iteration Story (interview talking point)

v1 flagged anomalies but Claude's own analysis identified two problems: the model was chasing high-dollar legitimate transactions instead of actual fraud signatures, and the contamination rate didn't match the real fraud prevalence.

v2 addressed both — log-transforming Amount removed the dollar-size bias, and adding Local Outlier Factor to the ensemble improved coverage of fraud patterns that blend in globally but stand out locally.

This feedback loop (build → run → AI critiques → iterate) is the core of the agentic workflow.

---

## License

MIT
