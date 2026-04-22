"""
Transaction Anomaly Detection Agent
====================================
A fintech-grade agentic AI that ingests transaction data,
detects anomalies using Isolation Forest, gets natural language
insights from Claude, and outputs a console report + Excel file.

Usage:
    python agent.py --data creditcard.csv
    python agent.py --data sample_transactions.csv  (use generate_sample_data.py first)
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from openpyxl.styles import Font, PatternFill
import anthropic


# ─────────────────────────────────────────────
#  AGENT CLASS
# ─────────────────────────────────────────────

class TransactionAnomalyAgent:
    """
    Agentic loop:
      1. load_data       → ingest CSV
      2. detect_anomalies → Isolation Forest scoring
      3. analyze_with_llm → Claude explains the findings
      4. print_report    → formatted console output
      5. export_to_excel → saves flagged rows + summary + AI analysis
    """

    def __init__(self, api_key: str = None, contamination: float = 0.01):
        """
        Args:
            api_key:       Anthropic API key (falls back to ANTHROPIC_API_KEY env var)
            contamination: Expected fraction of anomalies (default 1%)
        """
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )
        self.contamination = contamination
        self.iso_forest = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.df: pd.DataFrame = None
        self.anomalies: pd.DataFrame = None
        self.llm_analysis: str = ""

    # ── Step 1 ────────────────────────────────
    def load_data(self, filepath: str) -> "TransactionAnomalyAgent":
        print(f"\n[AGENT] Loading data from '{filepath}' ...")
        self.df = pd.read_csv(filepath)
        print(f"[AGENT] Loaded {len(self.df):,} transactions  |  {len(self.df.columns)} columns")
        return self

    # ── Step 2 ────────────────────────────────
    def detect_anomalies(self) -> "TransactionAnomalyAgent":
        print("\n[AGENT] Running Isolation Forest anomaly detection ...")

        # Use all numeric columns except ground-truth labels
        ignore = {"Class", "class", "label", "fraud", "id", "ID"}
        feature_cols = [
            c for c in self.df.select_dtypes(include=[np.number]).columns
            if c not in ignore
        ]

        X = self.df[feature_cols].fillna(0)
        X_scaled = self.scaler.fit_transform(X)

        preds = self.iso_forest.fit_predict(X_scaled)
        scores = self.iso_forest.score_samples(X_scaled)

        self.df["anomaly_flag"] = (preds == -1).astype(int)
        self.df["anomaly_score"] = -scores          # higher = more anomalous

        self.anomalies = self.df[self.df["anomaly_flag"] == 1].copy()
        rate = len(self.anomalies) / len(self.df) * 100

        print(f"[AGENT] Flagged {len(self.anomalies):,} anomalies  ({rate:.2f}% of total)")
        return self

    # ── Step 3 ────────────────────────────────
    def analyze_with_llm(self) -> "TransactionAnomalyAgent":
        print("\n[AGENT] Asking Claude to analyze findings ...")

        # Build a compact summary to send to the LLM
        summary: dict = {
            "total_transactions": len(self.df),
            "anomaly_count": len(self.anomalies),
            "anomaly_rate_pct": round(len(self.anomalies) / len(self.df) * 100, 3),
        }

        if "Amount" in self.anomalies.columns:
            summary["amount_stats"] = {
                "mean_anomalous":  round(float(self.anomalies["Amount"].mean()), 2),
                "max_anomalous":   round(float(self.anomalies["Amount"].max()), 2),
                "total_at_risk":   round(float(self.anomalies["Amount"].sum()), 2),
                "mean_normal":     round(float(self.df[self.df["anomaly_flag"] == 0]["Amount"].mean()), 2),
            }

        if "Class" in self.df.columns:
            actual_fraud = int(self.df["Class"].sum())
            caught = int(self.anomalies["Class"].sum()) if "Class" in self.anomalies.columns else 0
            summary["ground_truth"] = {
                "known_fraud_cases":  actual_fraud,
                "fraud_caught":       caught,
                "recall_pct":         round(caught / actual_fraud * 100, 1) if actual_fraud else 0,
            }

        # Top-5 worst offenders
        top_cols = ["anomaly_score"] + [c for c in ["Amount", "Time", "Class"] if c in self.anomalies.columns]
        summary["top_5_anomalies"] = (
            self.anomalies.nlargest(5, "anomaly_score")[top_cols]
            .round(4)
            .to_dict(orient="records")
        )

        prompt = f"""You are a senior fintech fraud analyst reviewing an automated anomaly detection report.

Detection Summary (JSON):
{json.dumps(summary, indent=2)}

Please provide:
1. EXECUTIVE SUMMARY — 2-3 sentences on the overall risk picture.
2. KEY PATTERNS — bullet points on what the anomaly data suggests (amounts, timing, distribution shifts).
3. RECOMMENDED ACTIONS — concrete next steps for the fraud operations team.

Be direct, specific, and actionable. Use plain text with clear section headers."""

        response = self.client.messages.create(
            model="claude-opus-4-6",
            max_tokens=700,
            messages=[{"role": "user", "content": prompt}],
        )
        self.llm_analysis = response.content[0].text
        return self

    # ── Step 4 ────────────────────────────────
    def print_report(self) -> "TransactionAnomalyAgent":
        bar = "=" * 68
        thin = "-" * 68
        print(f"\n{bar}")
        print("        TRANSACTION ANOMALY DETECTION REPORT")
        print(f"        {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
        print(bar)

        # ── Summary stats
        print("\n  SUMMARY")
        print(thin)
        print(f"  Total Transactions Scanned : {len(self.df):>10,}")
        print(f"  Anomalies Detected         : {len(self.anomalies):>10,}")
        print(f"  Anomaly Rate               : {len(self.anomalies)/len(self.df)*100:>9.2f}%")

        if "Amount" in self.anomalies.columns:
            print(f"  Avg Anomalous Amount       : ${self.anomalies['Amount'].mean():>9.2f}")
            print(f"  Max Anomalous Amount       : ${self.anomalies['Amount'].max():>9.2f}")
            print(f"  Total Value at Risk        : ${self.anomalies['Amount'].sum():>12,.2f}")

        # ── Ground truth (Kaggle dataset has 'Class' column)
        if "Class" in self.df.columns:
            actual = int(self.df["Class"].sum())
            caught = int(self.anomalies["Class"].sum())
            recall = caught / actual * 100 if actual > 0 else 0
            print(f"\n  FRAUD LABEL PERFORMANCE  (ground truth available)")
            print(thin)
            print(f"  Known Fraud in Dataset     : {actual:>10,}")
            print(f"  Fraud Cases Caught         : {caught:>10,}")
            print(f"  Recall Rate                : {recall:>9.1f}%")

        # ── Top 10 riskiest
        print(f"\n  TOP 10 HIGHEST-RISK TRANSACTIONS")
        print(thin)
        top10 = self.anomalies.nlargest(10, "anomaly_score")
        show_cols = ["anomaly_score"] + [c for c in ["Amount", "Time", "Class"] if c in top10.columns]
        print(top10[show_cols].to_string())

        # ── LLM analysis
        print(f"\n  AI ANALYSIS  (Claude)")
        print(thin)
        print(self.llm_analysis)
        print(f"\n{bar}\n")
        return self

    # ── Step 5 ────────────────────────────────
    def export_to_excel(self, output_path: str = "anomaly_report.xlsx") -> "TransactionAnomalyAgent":
        print(f"[AGENT] Exporting Excel report → '{output_path}' ...")

        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

            # Sheet 1 — Flagged transactions
            self.anomalies.sort_values("anomaly_score", ascending=False).to_excel(
                writer, sheet_name="Flagged Transactions", index=False
            )

            # Sheet 2 — Summary
            rows = [
                ("Total Transactions",   len(self.df)),
                ("Anomalies Detected",   len(self.anomalies)),
                ("Anomaly Rate (%)",     round(len(self.anomalies) / len(self.df) * 100, 3)),
            ]
            if "Amount" in self.anomalies.columns:
                rows += [
                    ("Avg Anomalous Amount ($)",   round(float(self.anomalies["Amount"].mean()), 2)),
                    ("Max Anomalous Amount ($)",   round(float(self.anomalies["Amount"].max()), 2)),
                    ("Total Value at Risk ($)",    round(float(self.anomalies["Amount"].sum()), 2)),
                ]
            if "Class" in self.df.columns:
                actual = int(self.df["Class"].sum())
                caught = int(self.anomalies["Class"].sum())
                rows += [
                    ("Known Fraud Cases",   actual),
                    ("Fraud Cases Caught",  caught),
                    ("Recall Rate (%)",     round(caught / actual * 100, 1) if actual else 0),
                ]
            rows.append(("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            pd.DataFrame(rows, columns=["Metric", "Value"]).to_excel(
                writer, sheet_name="Summary", index=False
            )

            # Sheet 3 — AI Analysis
            pd.DataFrame({"AI Analysis": [self.llm_analysis]}).to_excel(
                writer, sheet_name="AI Analysis", index=False
            )

            # ── Styling: red header on Flagged Transactions sheet
            wb = writer.book
            ws = wb["Flagged Transactions"]
            red_fill = PatternFill(start_color="C00000", end_color="C00000", fill_type="solid")
            white_bold = Font(color="FFFFFF", bold=True)
            for cell in ws[1]:
                cell.fill = red_fill
                cell.font = white_bold

            # Auto-width columns
            for sheet_name in writer.sheets:
                ws2 = wb[sheet_name]
                for col in ws2.columns:
                    max_len = max((len(str(c.value)) for c in col if c.value), default=10)
                    ws2.column_dimensions[col[0].column_letter].width = min(max_len + 4, 50)

        print(f"[AGENT] Done. Excel saved to '{output_path}'")
        return self

    # ── Full pipeline ─────────────────────────
    def run(self, filepath: str, output_excel: str = "anomaly_report.xlsx"):
        return (
            self
            .load_data(filepath)
            .detect_anomalies()
            .analyze_with_llm()
            .print_report()
            .export_to_excel(output_excel)
        )


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transaction Anomaly Detection Agent")
    parser.add_argument(
        "--data", default="sample_transactions.csv",
        help="Path to transaction CSV (default: sample_transactions.csv)"
    )
    parser.add_argument(
        "--output", default="anomaly_report.xlsx",
        help="Output Excel file path (default: anomaly_report.xlsx)"
    )
    parser.add_argument(
        "--contamination", type=float, default=0.01,
        help="Expected anomaly rate 0.0–0.5 (default: 0.01)"
    )
    args = parser.parse_args()

    agent = TransactionAnomalyAgent(contamination=args.contamination)
    agent.run(args.data, args.output)
