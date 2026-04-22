"""
Transaction Anomaly Detection Agent — Version 2
=================================================
Improvements over v1 (based on AI feedback from v1 report):

  PROBLEM 1: Model was biased toward large-amount transactions.
  FIX:       Log-transform Amount so dollar size doesn't dominate scoring.

  PROBLEM 2: Contamination rate (1%) didn't match real fraud rate (0.17%).
  FIX:       Auto-detect contamination from dataset size, or accept --contamination flag.

  PROBLEM 3: Single model (Isolation Forest) had blind spots in fraud feature space.
  FIX:       Ensemble Isolation Forest + Local Outlier Factor, combine scores.

  RESULT:    Higher recall on real fraud, fewer false positives on big legitimate transactions.

Usage:
    python agent_v2.py --data creditcard.csv
    python agent_v2.py --data creditcard.csv --contamination 0.002
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
from openpyxl.styles import Font, PatternFill
import anthropic


class TransactionAnomalyAgentV2:
    """
    Improved agentic pipeline:
      1. load_data         → ingest CSV
      2. engineer_features → log-transform Amount, preserve V1–V28
      3. detect_anomalies  → Isolation Forest + LOF ensemble
      4. evaluate          → compare v1 vs v2 metrics (if Class column present)
      5. analyze_with_llm  → Claude explains improvements and remaining gaps
      6. print_report      → formatted console output with v1 vs v2 comparison
      7. export_to_excel   → flagged rows + summary + comparison + AI analysis
    """

    def __init__(self, api_key: str = None, contamination: float = None):
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )
        self.contamination = contamination   # None = auto-detect from data
        self.scaler = StandardScaler()
        self.df: pd.DataFrame = None
        self.anomalies: pd.DataFrame = None
        self.llm_analysis: str = ""
        self.metrics: dict = {}

    # ── Step 1 ────────────────────────────────
    def load_data(self, filepath: str) -> "TransactionAnomalyAgentV2":
        print(f"\n[AGENT v2] Loading data from '{filepath}' ...")
        self.df = pd.read_csv(filepath)
        print(f"[AGENT v2] Loaded {len(self.df):,} transactions  |  {len(self.df.columns)} columns")

        # Auto-set contamination from real fraud rate if Class column exists
        if self.contamination is None:
            if "Class" in self.df.columns:
                real_rate = self.df["Class"].mean()
                # Use 2x the real rate to cast a slightly wider net
                self.contamination = min(real_rate * 2, 0.05)
                print(f"[AGENT v2] Auto-detected fraud rate: {real_rate*100:.3f}%  →  contamination set to {self.contamination*100:.3f}%")
            else:
                self.contamination = 0.005
                print(f"[AGENT v2] No Class column found  →  contamination defaulted to 0.5%")
        return self

    # ── Step 2 ────────────────────────────────
    def engineer_features(self) -> "TransactionAnomalyAgentV2":
        print("\n[AGENT v2] Engineering features ...")

        ignore = {"Class", "class", "label", "fraud", "id", "ID", "anomaly_flag", "anomaly_score"}
        feature_cols = [
            c for c in self.df.select_dtypes(include=[np.number]).columns
            if c not in ignore
        ]

        X = self.df[feature_cols].fillna(0).copy()

        # FIX 1: Log-transform Amount to reduce dollar-size bias
        if "Amount" in X.columns:
            X["Amount"] = np.log1p(X["Amount"])
            print(f"[AGENT v2] Log-transformed 'Amount' column  (was dominating anomaly scores)")

        # FIX 2: Time cyclical encoding (fraud patterns repeat in 24hr cycles)
        if "Time" in X.columns:
            seconds_per_day = 86_400
            X["Time_sin"] = np.sin(2 * np.pi * X["Time"] / seconds_per_day)
            X["Time_cos"] = np.cos(2 * np.pi * X["Time"] / seconds_per_day)
            X = X.drop(columns=["Time"])
            print(f"[AGENT v2] Encoded 'Time' as cyclical sin/cos features")

        self.feature_cols = list(X.columns)
        self.X_raw = X
        self.X_scaled = self.scaler.fit_transform(X)
        print(f"[AGENT v2] Feature matrix: {self.X_scaled.shape[0]:,} rows × {self.X_scaled.shape[1]} features")
        return self

    # ── Step 3 ────────────────────────────────
    def detect_anomalies(self) -> "TransactionAnomalyAgentV2":
        print(f"\n[AGENT v2] Running ensemble detection (contamination={self.contamination*100:.3f}%) ...")

        # Model A: Isolation Forest (global outliers)
        print("  → Fitting Isolation Forest ...")
        iso = IsolationForest(
            n_estimators=300,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1,
        )
        iso_scores = -iso.fit(self.X_scaled).score_samples(self.X_scaled)

        # Model B: Local Outlier Factor (local density outliers — better for fraud clusters)
        print("  → Fitting Local Outlier Factor ...")
        lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=self.contamination,
            n_jobs=-1,
        )
        lof.fit(self.X_scaled)
        lof_scores = -lof.negative_outlier_factor_

        # Ensemble: normalize both scores to [0,1] then average
        def normalize(arr):
            r = arr - arr.min()
            return r / (r.max() + 1e-9)

        iso_norm = normalize(iso_scores)
        lof_norm = normalize(lof_scores)
        ensemble_score = 0.5 * iso_norm + 0.5 * lof_norm

        # Flag top-N transactions by ensemble score
        n_flag = max(1, int(len(self.df) * self.contamination))
        threshold = np.sort(ensemble_score)[-n_flag]

        self.df["anomaly_score"]   = ensemble_score
        self.df["iso_score"]       = iso_norm
        self.df["lof_score"]       = lof_norm
        self.df["anomaly_flag"]    = (ensemble_score >= threshold).astype(int)

        self.anomalies = self.df[self.df["anomaly_flag"] == 1].copy()
        rate = len(self.anomalies) / len(self.df) * 100
        print(f"[AGENT v2] Flagged {len(self.anomalies):,} anomalies  ({rate:.3f}% of total)")
        return self

    # ── Step 4 ────────────────────────────────
    def evaluate(self) -> "TransactionAnomalyAgentV2":
        if "Class" not in self.df.columns:
            print("\n[AGENT v2] No Class column — skipping evaluation.")
            return self

        print("\n[AGENT v2] Evaluating against ground truth ...")
        y_true = self.df["Class"].values
        y_pred = self.df["anomaly_flag"].values

        actual_fraud   = int(y_true.sum())
        caught_fraud   = int(self.anomalies["Class"].sum())
        false_positives = int((self.anomalies["Class"] == 0).sum())

        self.metrics = {
            "actual_fraud":      actual_fraud,
            "caught_fraud":      caught_fraud,
            "false_positives":   false_positives,
            "total_flagged":     len(self.anomalies),
            "recall":            round(caught_fraud / actual_fraud * 100, 1) if actual_fraud else 0,
            "precision":         round(caught_fraud / len(self.anomalies) * 100, 1) if len(self.anomalies) else 0,
            "f1":                round(f1_score(y_true, y_pred) * 100, 1),
            # v1 baseline for comparison
            "v1_recall":         57.9,
            "v1_precision":      10.0,
            "v1_flagged":        2849,
        }
        print(f"[AGENT v2] Recall: {self.metrics['recall']}%  |  Precision: {self.metrics['precision']}%  |  F1: {self.metrics['f1']}%")
        return self

    # ── Step 5 ────────────────────────────────
    def analyze_with_llm(self) -> "TransactionAnomalyAgentV2":
        print("\n[AGENT v2] Asking Claude to analyze v2 results ...")

        summary = {
            "model_version": "v2 — Isolation Forest + LOF Ensemble",
            "improvements_applied": [
                "Log-transformed Amount to reduce dollar-size bias",
                "Cyclical time encoding (sin/cos) for temporal patterns",
                "Ensemble scoring: Isolation Forest + Local Outlier Factor",
                "Contamination rate matched to real fraud prevalence",
            ],
            "total_transactions": len(self.df),
            "anomaly_count":      len(self.anomalies),
            "anomaly_rate_pct":   round(len(self.anomalies) / len(self.df) * 100, 3),
        }

        if "Amount" in self.anomalies.columns:
            summary["amount_stats"] = {
                "mean_anomalous": round(float(self.anomalies["Amount"].mean()), 2),
                "max_anomalous":  round(float(self.anomalies["Amount"].max()), 2),
                "total_at_risk":  round(float(self.anomalies["Amount"].sum()), 2),
            }

        if self.metrics:
            summary["performance"] = {
                "v1_recall_pct":    self.metrics["v1_recall"],
                "v2_recall_pct":    self.metrics["recall"],
                "recall_delta":     round(self.metrics["recall"] - self.metrics["v1_recall"], 1),
                "v1_precision_pct": self.metrics["v1_precision"],
                "v2_precision_pct": self.metrics["precision"],
                "v1_flagged":       self.metrics["v1_flagged"],
                "v2_flagged":       self.metrics["total_flagged"],
                "f1_score":         self.metrics["f1"],
            }

        prompt = f"""You are a senior fintech ML engineer reviewing the results of an improved anomaly detection model (v2).

Model Changes & Results (JSON):
{json.dumps(summary, indent=2)}

Please provide:
1. EXECUTIVE SUMMARY — Did v2 improve over v1? By how much? Is this production-ready?
2. WHAT WORKED — Which improvements had the most impact and why.
3. REMAINING GAPS — What fraud is still being missed and why.
4. NEXT STEPS — What a v3 would need to do to reach 80%+ recall with acceptable precision.

Be direct and technically specific. Use plain text with clear section headers."""

        response = self.client.messages.create(
            model="claude-opus-4-6",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )
        self.llm_analysis = response.content[0].text
        return self

    # ── Step 6 ────────────────────────────────
    def print_report(self) -> "TransactionAnomalyAgentV2":
        bar  = "=" * 68
        thin = "-" * 68
        print(f"\n{bar}")
        print("        TRANSACTION ANOMALY DETECTION REPORT  —  v2")
        print(f"        {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
        print(bar)

        print("\n  SUMMARY")
        print(thin)
        print(f"  Total Transactions Scanned : {len(self.df):>10,}")
        print(f"  Anomalies Flagged          : {len(self.anomalies):>10,}")
        print(f"  Anomaly Rate               : {len(self.anomalies)/len(self.df)*100:>9.3f}%")

        if "Amount" in self.anomalies.columns:
            print(f"  Avg Anomalous Amount       : ${self.anomalies['Amount'].mean():>9.2f}")
            print(f"  Max Anomalous Amount       : ${self.anomalies['Amount'].max():>9.2f}")
            print(f"  Total Value at Risk        : ${self.anomalies['Amount'].sum():>12,.2f}")

        if self.metrics:
            print(f"\n  v1 vs v2 PERFORMANCE COMPARISON")
            print(thin)
            print(f"  {'Metric':<28} {'v1':>8}  {'v2':>8}  {'Delta':>8}")
            print(f"  {'-'*28} {'-'*8}  {'-'*8}  {'-'*8}")
            print(f"  {'Recall':<28} {self.metrics['v1_recall']:>7.1f}%  {self.metrics['recall']:>7.1f}%  {self.metrics['recall']-self.metrics['v1_recall']:>+7.1f}%")
            print(f"  {'Precision':<28} {self.metrics['v1_precision']:>7.1f}%  {self.metrics['precision']:>7.1f}%  {self.metrics['precision']-self.metrics['v1_precision']:>+7.1f}%")
            print(f"  {'F1 Score':<28} {'N/A':>8}  {self.metrics['f1']:>7.1f}%  {'':>8}")
            print(f"  {'Total Flagged':<28} {self.metrics['v1_flagged']:>8,}  {self.metrics['total_flagged']:>8,}  {self.metrics['total_flagged']-self.metrics['v1_flagged']:>+8,}")
            print(f"  {'Known Fraud Cases':<28} {self.metrics['actual_fraud']:>8,}")
            print(f"  {'Fraud Caught':<28} {self.metrics['caught_fraud']:>8,}")

        print(f"\n  TOP 10 HIGHEST-RISK TRANSACTIONS")
        print(thin)
        top10 = self.anomalies.nlargest(10, "anomaly_score")
        show = ["anomaly_score", "iso_score", "lof_score"] + [c for c in ["Amount", "Class"] if c in top10.columns]
        print(top10[show].round(4).to_string())

        print(f"\n  AI ANALYSIS  (Claude — v2 review)")
        print(thin)
        print(self.llm_analysis)
        print(f"\n{bar}\n")
        return self

    # ── Step 7 ────────────────────────────────
    def export_to_excel(self, output_path: str = "anomaly_report_v2.xlsx") -> "TransactionAnomalyAgentV2":
        print(f"[AGENT v2] Exporting Excel report → '{output_path}' ...")

        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

            # Sheet 1 — Flagged transactions
            self.anomalies.sort_values("anomaly_score", ascending=False).to_excel(
                writer, sheet_name="Flagged Transactions", index=False
            )

            # Sheet 2 — v1 vs v2 comparison
            if self.metrics:
                comp = pd.DataFrame([
                    ("Recall (%)",      self.metrics["v1_recall"],    self.metrics["recall"],    f"{self.metrics['recall']-self.metrics['v1_recall']:+.1f}%"),
                    ("Precision (%)",   self.metrics["v1_precision"], self.metrics["precision"], f"{self.metrics['precision']-self.metrics['v1_precision']:+.1f}%"),
                    ("F1 Score (%)",    "N/A",                        self.metrics["f1"],         "—"),
                    ("Total Flagged",   self.metrics["v1_flagged"],   self.metrics["total_flagged"], f"{self.metrics['total_flagged']-self.metrics['v1_flagged']:+,}"),
                    ("Fraud Caught",    self.metrics["caught_fraud"],  self.metrics["caught_fraud"],  "—"),
                ], columns=["Metric", "v1", "v2", "Delta"])
                comp.to_excel(writer, sheet_name="v1 vs v2 Comparison", index=False)

            # Sheet 3 — Summary
            rows = [
                ("Total Transactions",  len(self.df)),
                ("Anomalies Flagged",   len(self.anomalies)),
                ("Anomaly Rate (%)",    round(len(self.anomalies)/len(self.df)*100, 3)),
                ("Report Generated",    datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ]
            pd.DataFrame(rows, columns=["Metric", "Value"]).to_excel(
                writer, sheet_name="Summary", index=False
            )

            # Sheet 4 — AI Analysis
            pd.DataFrame({"AI Analysis": [self.llm_analysis]}).to_excel(
                writer, sheet_name="AI Analysis", index=False
            )

            # Styling
            wb = writer.book
            red_fill   = PatternFill(start_color="C00000", end_color="C00000", fill_type="solid")
            green_fill = PatternFill(start_color="1B5E20", end_color="1B5E20", fill_type="solid")
            white_bold = Font(color="FFFFFF", bold=True)

            for cell in wb["Flagged Transactions"][1]:
                cell.fill = red_fill
                cell.font = white_bold

            if "v1 vs v2 Comparison" in wb.sheetnames:
                for cell in wb["v1 vs v2 Comparison"][1]:
                    cell.fill = green_fill
                    cell.font = white_bold

            for sheet_name in writer.sheets:
                ws = wb[sheet_name]
                for col in ws.columns:
                    max_len = max((len(str(c.value)) for c in col if c.value), default=10)
                    ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 50)

        print(f"[AGENT v2] Done. Excel saved to '{output_path}'")
        return self

    # ── Full pipeline ─────────────────────────
    def run(self, filepath: str, output_excel: str = "anomaly_report_v2.xlsx"):
        return (
            self
            .load_data(filepath)
            .engineer_features()
            .detect_anomalies()
            .evaluate()
            .analyze_with_llm()
            .print_report()
            .export_to_excel(output_excel)
        )


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transaction Anomaly Detection Agent v2")
    parser.add_argument("--data",          default="sample_transactions.csv")
    parser.add_argument("--output",        default="anomaly_report_v2.xlsx")
    parser.add_argument("--contamination", type=float, default=None,
                        help="Override contamination rate (default: auto-detect)")
    args = parser.parse_args()

    agent = TransactionAnomalyAgentV2(contamination=args.contamination)
    agent.run(args.data, args.output)
