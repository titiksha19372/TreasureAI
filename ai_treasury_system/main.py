"""
AI-Integrated Treasury Management System
Main Runner — Executes All 5 Modules

Author  : Titiksha Sharad Patil
Institute: G.H. Raisoni College of Engineering and Management, Wagholi
Mentor  : Prof. Sachin Y. Zurange

Paper   : AI-Integrated Enterprise Treasury and Capital Risk Management
          Systems: A Multi-Criteria Comparative Evaluation in BFSI Institutions
"""

import os, sys, json, csv
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


BANNER = """
╔══════════════════════════════════════════════════════════╗
║       AI-INTEGRATED TREASURY MANAGEMENT SYSTEM          ║
║       BFSI Risk & Forecasting Platform                  ║
║       Author: Titiksha Sharad Patil                                    ║
╚══════════════════════════════════════════════════════════╝
"""


def run_all(verbose=True, filepath=None):
    if verbose:
        print(BANNER)
        print(f"  Run started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Split ratio : 80% Train / 20% Test")
        print(f"  Modules     : 9")
        print()

    results = []

    # ── Module 1: Cash Flow Forecasting ──
    if verbose:
        print("  [1/9] Running Cash Flow Forecasting (LSTM)...")
    from modules.cash_flow_forecasting import run as run_cf
    r1 = run_cf(verbose=verbose, filepath=filepath)
    results.append(r1)

    # ── Module 2: Fraud & Anomaly Detection ──
    if verbose:
        print("\n  [2/9] Running Fraud & Anomaly Detection (IF + XGBoost)...")
    from modules.fraud_detection import run as run_fd
    r2 = run_fd(verbose=verbose, filepath=filepath)
    results.append(r2)

    # ── Module 3: Risk Scoring ──
    if verbose:
        print("\n  [3/9] Running Risk Scoring (Random Forest)...")
    from modules.risk_scoring import run as run_rs
    r3 = run_rs(verbose=verbose, filepath=filepath)
    results.append(r3)

    # ── Module 4: Expense Tracking ──
    if verbose:
        print("\n  [4/9] Running Expense Tracking (Gradient Boosting)...")
    from modules.expense_tracking import run as run_et
    r4 = run_et(verbose=verbose, filepath=filepath)
    results.append(r4)

    # ── Module 5: Treasury Dashboard ──
    if verbose:
        print("\n  [5/9] Running Treasury Dashboard (Ensemble)...")
    from modules.treasury_dashboard import run as run_td
    r5 = run_td(verbose=verbose, module_results=results, filepath=filepath)
    results.append(r5)

    # ── Module 6: Liquidity Analysis ──
    if verbose:
        print("\n  [6/9] Running Liquidity Analysis (K-Means + Time Series)...")
    from modules.liquidity_analysis import run as run_la
    r6 = run_la(verbose=verbose, filepath=filepath)
    results.append(r6)

    # ── Module 7: Currency Risk Management ──
    if verbose:
        print("\n  [7/9] Running Currency Risk Management (VaR + Statistical)...")
    from modules.currency_risk import run as run_cr
    r7 = run_cr(verbose=verbose, filepath=filepath)
    results.append(r7)

    # ── Module 8: Compliance Monitoring ──
    if verbose:
        print("\n  [8/9] Running Compliance Monitoring (Rule-Based + ML)...")
    from modules.compliance_monitoring import run as run_cm
    r8 = run_cm(verbose=verbose, filepath=filepath)
    results.append(r8)

    # ── Module 9: Investment Portfolio Optimization ──
    if verbose:
        print("\n  [9/9] Running Investment Portfolio Optimization (MPT + Risk Parity)...")
    from modules.investment_optimization import run as run_io
    r9 = run_io(verbose=verbose, filepath=filepath)
    results.append(r9)

    # ── Final Summary Table ──
    if verbose:
        print("\n")
        print("╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗")
        print("║                               FINAL RESULTS SUMMARY                                              ║")
        print("╠══════════════════════════════════════════════════════════════════════════════════════════════════════╣")
        print(f"  {'Module':<35} {'Algorithm':<35} {'Acc':>6} {'F1':>6}")
        print("  " + "-"*82)

    accs, f1s = [], []
    for r in results:
        acc = r["accuracy"] * 100
        f1  = r["f1_score"] * 100
        accs.append(acc)
        f1s.append(f1)
        if verbose:
            print(f"  {r['module']:<35} {r['algorithm']:<35} {acc:>5.1f}% {f1:>5.1f}%")

    mean_acc = sum(accs) / len(accs)
    mean_f1  = sum(f1s)  / len(f1s)

    if verbose:
        print("  " + "-"*82)
        print(f"  {'MEAN (all modules)':<35} {'':35} {mean_acc:>5.1f}% {mean_f1:>5.1f}%")
        print("╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝")

    # ── Save results ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # JSON
    json_path = os.path.join(RESULTS_DIR, f"results_{ts}.json")
    safe_results = []
    for r in results:
        sr = {k: v for k, v in r.items()
              if not isinstance(v, (list, dict)) or k in
              ("risk_distribution", "category_distribution", "dashboard_status",
               "feature_importances")}
        safe_results.append(sr)
    with open(json_path, "w") as f:
        json.dump(safe_results, f, indent=2)

    # CSV
    csv_path = os.path.join(RESULTS_DIR, f"results_{ts}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Module", "Algorithm", "Accuracy", "Precision", "Recall", "F1 Score"])
        for r in results:
            w.writerow([
                r["module"], r["algorithm"],
                f"{r['accuracy']*100:.1f}%",
                f"{r['precision']*100:.1f}%",
                f"{r['recall']*100:.1f}%",
                f"{r['f1_score']*100:.1f}%",
            ])
        w.writerow([])
        w.writerow(["MEAN", "", f"{mean_acc:.1f}%", "", "", f"{mean_f1:.1f}%"])

    if verbose:
        print(f"\n  Results saved to:")
        print(f"    JSON → {json_path}")
        print(f"    CSV  → {csv_path}")
        print(f"\n  Run completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return results


if __name__ == "__main__":
    run_all()
