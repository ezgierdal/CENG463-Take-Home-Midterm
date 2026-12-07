"""Typeset the tables that appear in the report.

The notebooks write every table as .csv (raw values) and as a plain .tex dump. For the tables used in
report/main.tex this module rewrites the .tex file from the .csv with readable column headers and a
sensible number of decimals. Only the presentation changes; every value comes from the .csv.

Usage (from the repository root, after the notebooks):  python -m src.report_tables
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

from .config import TABLES

# ----------------------------------------------------------------------------------------- helpers

_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(x) -> str:
    """Escape a text cell for LaTeX."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return "".join(_ESC.get(ch, ch) for ch in str(x).replace("`", ""))


def _sign(s: str) -> str:
    return "$-$" + s[1:] if s.startswith("-") else s


def num(x, d: int = 3) -> str:
    """Fixed decimals, typographic minus, '--' for missing."""
    if pd.isna(x):
        return "--"
    return _sign(f"{x:.{d}f}")


def intc(x) -> str:
    """Whole number with thousands separators (dollars, counts)."""
    if pd.isna(x):
        return "--"
    return _sign(f"{x:,.0f}")


def ci(lo, hi, d: int = 3) -> str:
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def pm(s) -> str:
    """'0.7151 ± 0.0114' strings written by the notebooks."""
    return str(s).replace("±", r"$\pm$")


def stack(text: str) -> str:
    """Two-line column header."""
    return r"\shortstack{" + text + "}"


def P(width: str) -> str:
    """Left-aligned paragraph column."""
    return r">{\raggedright\arraybackslash}p{" + width + "}"


def tabular(spec: str, header: str | list[str], rows: list[list[str]]) -> str:
    head = header if isinstance(header, str) else " & ".join(header) + r" \\" + "\n"
    body = "".join(" & ".join(r) + r" \\" + "\n" for r in rows)
    return (f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\\midrule\n{body}"
            "\\bottomrule\n\\end{tabular}\n")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv", keep_default_na=True)


# ------------------------------------------------------------------------------------------ tables

def environment():
    d = read("environment")
    names = {"python": "Python", "platform": "Platform", "processor": "Processor", "cpu_count": "CPU cores"}
    rows = [[esc(names.get(r.item, r.item)), esc(r.value)] for r in d.itertuples()]
    return tabular("ll", ["Item", "Version / value"], rows)


def _quantity_value(name):
    d = read(name)
    rows = []
    for q, v in zip(d.quantity, d.value):
        try:
            f = float(v)
            v = f"{f:,.0f}" if f.is_integer() else f"{f:.2f}"
        except ValueError:
            pass
        rows.append([esc(q), esc(v)])
    return tabular("lr", ["Quantity", "Value"], rows)


def q1_audit_summary():
    return _quantity_value("q1_audit_summary")


def q3_audit_overview():
    return _quantity_value("q3_audit_overview")


def q1_audit_columns_report():
    d = read("q1_audit_columns_report")
    rows = []
    for r in d.itertuples(index=False):
        col, role, code, miss, top, iqr, flags = r
        code = "--" if code == "-" else esc(code)
        note = "" if pd.isna(flags) else esc(flags).replace("->", r"$\to$")
        rows.append([r"\texttt{" + esc(col) + "}", esc(role), code, num(miss, 1), num(top, 1), intc(iqr), note])
    return tabular("llllrr" + P("5.4cm"),
                   ["Column", "Role", "Missing code", r"Missing [\%]", r"Top level [\%]", "IQR outliers", "Note"],
                   rows)


def q1_leakage_demo_report():
    d = read("q1_leakage_demo_report")
    rows = [[esc(r[0]), esc(r[1]), esc(r[2]), pm(r[3]), pm(r[4]), pm(r[5])] for r in d.itertuples(index=False)]
    return tabular("ll" + P("5.6cm") + "ccc", ["Exp.", "Status", "Procedure", "ROC-AUC", "PR-AUC", "Macro-F1"], rows)


def q1_split_sizes():
    d = read("q1_split_sizes")
    rows = [[esc(r.partition), intc(r.n_rows), intc(r.n_positive), num(r[3], 1), num(r[4], 2)]
            for r in d.itertuples(index=False)]
    return tabular("lrrrr", ["Partition", "Rows", "Positives", r"Share [\%]", r"Positive rate [\%]"], rows)


def q2_search_space():
    d = read("q2_search_space")
    rows = [[esc(m), esc(s).replace(" in ", r" $\in$ ")] for m, s in zip(d.model, d["search space"])]
    return tabular("l" + P("11cm"), ["Model", "Search space"], rows)


def q1_stratified_vs_random():
    d = read("q1_stratified_vs_random")
    head = ("& & & \\multicolumn{3}{c}{Largest deviation of a partition [pp]} & Val./test without \\\\\n"
            "\\cmidrule(lr){4-6}\n"
            "$n$ & Positives & Method & mean & 95th percentile & worst & a positive [\\%] \\\\\n")
    rows = [[intc(r.n), intc(r.n_positive), esc(r.method), num(r.mean_max_dev_pp), num(r.p95_max_dev_pp),
             num(r.worst_max_dev_pp), num(r.pct_runs_val_or_test_without_positives, 1)]
            for r in d.itertuples(index=False)]
    return tabular("rrlrrrr", head, rows)


def q1_temporal_validity():
    d = read("q1_temporal_validity")
    head = ("& \\multicolumn{2}{c}{Rows} & \\multicolumn{2}{c}{Positive rate [\\%]} & Train contacted & "
            "\\multicolumn{2}{c}{Macro-F1} & \\multicolumn{2}{c}{ROC-AUC} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
            "Fold & train & test & train & test & before [\\%] & time & random & time & random \\\\\n")
    rows = [[esc(r[0]), intc(r[1]), intc(r[2]), num(r[3], 2), num(r[4], 2), num(r[5], 2),
             num(r[6]), num(r[7]), num(r[8]), num(r[9])] for r in d.itertuples(index=False)]
    return tabular("lrrrrrrrrr", head, rows)


def q2_cv_best():
    d = read("q2_cv_best")
    finalized = {"no (NB variant not selected)": "no (lost to Bernoulli NB)"}
    rows = []
    for r in d.itertuples(index=False):
        params = json.loads(r.best_params)
        p = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "--"
        rows.append([esc(r.model), esc(p), pm(r.cv_macro_f1), pm(r.cv_accuracy), pm(r.cv_roc_auc), pm(r.cv_pr_auc),
                     num(r.cv_train_macro_f1), esc(finalized.get(r.finalized, r.finalized))])
    return tabular("l" + P("3.3cm") + "cccc r" + P("1.9cm"),
                   ["Model", "Best hyper-parameters", "Macro-F1", "Accuracy", "ROC-AUC", "PR-AUC",
                    stack(r"Training-fold\\Macro-F1"), "Finalised"], rows)


def q2_val_metrics():
    d = read("q2_val_metrics")
    rows = [[esc(r.model), num(r.accuracy), num(r.balanced_accuracy), num(r.macro_f1),
             ci(r.macro_f1_ci95_low, r.macro_f1_ci95_high), num(r.roc_auc), num(r.pr_auc)]
            for r in d.itertuples(index=False)]
    return tabular("lrrrcrr", ["Model", "Accuracy", "Balanced acc.", "Macro-F1", r"Macro-F1 95\% CI",
                               "ROC-AUC", "PR-AUC"], rows)


def q2_val_per_class():
    d = read("q2_val_per_class")
    rows = [[esc(r.model), esc(r[1]), num(r.precision), num(r.recall), num(r.f1), intc(r.support)]
            for r in d.itertuples(index=False)]
    return tabular("llrrrr", ["Model", "Class", "Precision", "Recall", "F1", "Support"], rows)


def q2_imbalance_interventions():
    d = read("q2_imbalance_interventions")
    head = ("& & CV & \\multicolumn{6}{c}{Validation} \\\\\n\\cmidrule(lr){4-9}\n"
            "Exp. & Configuration & Macro-F1 & Accuracy & Macro-F1 & Precision (yes) & Recall (yes) & F1 (yes) & "
            "Recall (no) \\\\\n")
    rows = [[esc(r.exp), esc(r.configuration), pm(r.cv_macro_f1), num(r.val_accuracy), num(r.val_macro_f1),
             num(r.val_precision_yes), num(r.val_recall_yes), num(r.val_f1_yes), num(r.val_recall_no)]
            for r in d.itertuples(index=False)]
    return tabular("llcrrrrrr", head, rows)


def _r2(x) -> str:
    # an R^2 that rounds to zero keeps one more decimal so that its sign stays visible
    return num(x, 4) if round(x, 3) == 0 else num(x, 3)


def q2_error_examples_secondary_report():
    d = read("q2_error_examples_secondary_report")
    rows = [[str(r.row_id), esc(r.error.split()[0]), num(r.log10_odds_yes, 2), str(r.age), esc(r.job),
             esc(r.education), esc(r.contact), esc(r.month), str(r.campaign),
             "--" if pd.isna(r.pdays) else f"{r.pdays:.0f}", str(r.previous), esc(r.poutcome), num(r.euribor3m)]
            for r in d.itertuples(index=False)]
    return tabular("rlrrllllrrrlr", ["Row", "Error", r"$\log_{10}$ odds (yes)", "Age", "Job", "Education",
                                     "Contact", "Month", "Campaign", "pdays", "Previous", "poutcome", "euribor3m"],
                   rows)


def q3_model_comparison_report():
    d = read("q3_model_comparison_report")
    head = ("& \\multicolumn{2}{c}{5-fold CV (training)} & \\multicolumn{4}{c}{Validation} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\n"
            "Model & RMSLE & RMSE [\\$] & MAE [\\$] & RMSE [\\$] & $R^2$ & Mean residual [\\$] \\\\\n")
    rows = [[esc(r[0]), pm(r[1]), pm(r[2]), intc(r[3]), intc(r[4]), _r2(r[5]), intc(r[6])]
            for r in d.itertuples(index=False)]
    return tabular("lccrrrr", head, rows)


def q3_selection_metric_sensitivity():
    d = read("q3_selection_metric_sensitivity")
    rows = [[intc(r[0]), intc(r[1]), intc(r[2]), intc(r[3]), num(r[4]), str(r[5]), intc(r[6])]
            for r in d.itertuples(index=False)]
    return tabular("rrrrrrr", [r"$\alpha$", r"RMSE [\$]", stack(r"RMSE without the\\two largest errors [\$]"),
                               r"MAE [\$]", "RMSLE", stack(r"Row of the\\largest error"), r"Largest error [\$]"],
                   rows)


def q3_largest_residuals():
    d = read("q3_largest_residuals")
    rows = [[str(r.row_id), intc(r[1]), intc(r[2]), intc(r[3]), num(r.abs_pct_error, 1), intc(r.GrLivArea),
             str(r.OverallQual), str(r.YearBuilt), intc(r.LotArea), esc(r.Neighborhood), esc(r.SaleCondition),
             esc(r.SaleType)] for r in d.itertuples(index=False)]
    return tabular("rrrrrrrrrlll", ["Row", r"Actual [\$]", r"Predicted [\$]", r"Residual [\$]",
                                    r"$|$error$|$ [\%]", "GrLivArea", "OverallQual", "YearBuilt", "LotArea",
                                    "Neighborhood", "SaleCondition", "SaleType"], rows)


def q3_residuals_by_group():
    d = read("q3_residuals_by_group")
    groups = {"price_quintile": "Price quintile"}
    rows = [[esc(groups.get(r.group, r.group)), esc(r.level), str(r.n), intc(r[3]), intc(r[4])]
            for r in d.itertuples(index=False)]
    return tabular("llrrr", ["Group", "Level", "$n$", r"Mean residual [\$]", r"MAE [\$]"], rows)


def q3_test_metrics():
    d = read("q3_test_metrics")
    rows = [[esc(r[0]), intc(r[1]), intc(r[2]), _r2(r[3]), num(r[4]),
             "--" if pd.isna(r.selected) or r.selected == "" else esc(r.selected)]
            for r in d.itertuples(index=False)]
    return tabular("lrrrrl", ["Model", r"MAE [\$]", r"RMSE [\$]", "$R^2$", "RMSLE", "Selected"], rows)


def q4_comparison():
    d = read("q4_comparison")
    head = ("& CV & \\multicolumn{4}{c}{Validation} & \\multicolumn{2}{c}{Time [s]} & \\\\\n"
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n"
            "Model & Macro-F1 & Macro-F1 & Accuracy & ROC-AUC & PR-AUC & training & inference & Class balancing \\\\\n")
    rows = [[esc(r.model), pm(r.cv_macro_f1), num(r.val_macro_f1), num(r.val_accuracy), num(r.val_roc_auc),
             num(r.val_pr_auc), num(r.train_time_s), num(r.inference_time_s), esc(r.class_balancing)]
            for r in d.itertuples(index=False)]
    return tabular("lcrrrrrrl", head, rows)


_PATH_TERMS = [("missingindicator_pdays > 0.5", "pdays missing"), ("missingindicator_pdays <= 0.5", "pdays known"),
               ("contact_cellular > 0.5", "contact = cellular"),
               ("contact_cellular <= 0.5", r"contact $\ne$ cellular"),
               ("default_no > 0.5", "default = no"), ("default_no <= 0.5", r"default $\ne$ no")]


def _path(p: str) -> str:
    for a, b in _PATH_TERMS:
        p = p.replace(a, b)
    return (p.replace("  AND  ", r" $\wedge$ ").replace("<=", r"$\le$").replace("-46.6", "$-$46.6")
            .replace("_", r"\_"))


def q4_small_tree_paths():
    d = read("q4_small_tree_paths")
    head = ("& & & \\multicolumn{2}{c}{Training} & \\multicolumn{2}{c}{Validation} \\\\\n"
            "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
            "Leaf & Path & Prediction & rows & yes [\\%] & rows & yes [\\%] \\\\\n")
    rows = [[str(r.leaf), _path(r.path), esc(r.predicted), intc(r.n_train), num(r[4], 1), intc(r.n_val), num(r[6], 1)]
            for r in d.itertuples(index=False)]
    return tabular("r" + P("8.2cm") + "lrrrr", head, rows)


def q4_rf_tree_correlation():
    d = read("q4_rf_tree_correlation")
    rows = [[esc(r[0]), num(r[1]), num(r[2]), num(r[3]), num(r[4])] for r in d.itertuples(index=False)]
    return tabular("lrrrr", [r"\texttt{max\_features}", stack(r"Mean pairwise\\tree correlation"),
                             stack(r"Mean single-tree\\ROC-AUC"), stack(r"Forest\\ROC-AUC"),
                             stack(r"Forest\\Macro-F1")], rows)


def q5_candidates():
    d = read("q5_candidates")
    rows = [[esc(r[0]), esc(r[1]), esc(r[2].replace("; ", ", ")), esc(r[3])] for r in d.itertuples(index=False)]
    return tabular("ll" + P("6.2cm") + "l", ["Model", "Family", "Frozen hyper-parameters", "Class balancing"], rows)


def q5_cv_summary():
    d = read("q5_cv_summary")

    def ms(m, s):
        return f"{m:.4f} $\\pm$ {s:.4f}"
    rows = [[esc(r.model), ms(r.macro_f1_mean, r.macro_f1_std), ms(r.accuracy_mean, r.accuracy_std),
             ms(r.roc_auc_mean, r.roc_auc_std), ms(r.pr_auc_mean, r.pr_auc_std)] for r in d.itertuples(index=False)]
    return tabular("lcccc", ["Model", "Macro-F1", "Accuracy", "ROC-AUC", "PR-AUC"], rows)


def q5_robustness_wide():
    d = read("q5_robustness_wide")
    head = ("& \\multicolumn{5}{c}{A: numeric noise, severity [$\\times$ SD]} & "
            "\\multicolumn{4}{c}{B: missing inputs, rate} & \\multicolumn{2}{c}{Clean score kept [\\%]} \\\\\n"
            "\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-12}\n"
            "Model & 0 & 0.1 & 0.25 & 0.5 & 1.0 & 0 & 0.1 & 0.25 & 0.5 & A at 0.5 & B at 0.25 \\\\\n")
    rows = [[esc(r[0])] + [num(v) for v in r[1:10]] + [num(100 * r[10], 1), num(100 * r[11], 1)]
            for r in d.itertuples(index=False)]
    return tabular("lrrrrrrrrrrr", head, rows)


def q5_paired_bootstrap():
    d = read("q5_paired_bootstrap")
    rows = [[esc(r.pair.split(":")[0]), esc(r.model_A), esc(r.model_B), esc(r.data), intc(r.n),
             num(r.observed_diff_A_minus_B), ci(r.ci95_low, r.ci95_high), num(r.share_resamples_diff_le_0, 4)]
            for r in d.itertuples(index=False)]
    return tabular("llllrrcr", ["Pair", "Model A", "Model B", "Data", "$n$", "Difference (A $-$ B)", r"95\% CI",
                                r"Share of resamples $\le 0$"], rows)


def q5_mcda_table():
    d = read("q5_mcda_table")
    head = ("& \\multicolumn{5}{c}{Raw measures} & \\multicolumn{5}{c}{Values in $[0,1]$ (1 = best)} & & \\\\\n"
            "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n"
            "Model & \\shortstack{CV\\\\Macro-F1} & \\shortstack{Robust-\\\\ness} & \\shortstack{Interpre-\\\\tability} "
            "& \\shortstack{Time\\\\{[s]}} & \\shortstack{Comple-\\\\xity}\n"
            " & Perf. & Rob. & Interp. & Cost & Compl. & Score & Rank \\\\\n")
    rows = [[esc(r.model), num(r.cv_macro_f1), num(r.robustness_mean_retained), str(r.interpretability_1to5),
             num(r.time_s, 2), str(r.complexity_1to3), num(r.value_performance, 2), num(r.value_robustness, 2),
             num(r.value_interpretability, 2), num(r.value_cost, 2), num(r.value_complexity, 2),
             num(r.weighted_score), str(r.rank)] for r in d.itertuples(index=False)]
    return tabular("lrrrrrrrrrrrr", head, rows)


def q5_mcda_sensitivity_oat():
    d = read("q5_mcda_sensitivity_oat")
    weights = {"chosen (ROC)": "chosen (rank-order centroid)"}
    rows = [[esc(weights.get(r.weights, r.weights)).replace(" x", r" $\times$"), esc(r.winner), esc(r.runner_up),
             num(r.margin)] for r in d.itertuples(index=False)]
    return tabular("lllr", ["Weights", "Winner", "Runner-up", "Margin"], rows)


def q5_selection_rule():
    d = read("q5_selection_rule")
    rows = []
    for step, result in zip(d.step, d.result):
        step = esc(step[0].upper() + step[1:]).replace(" - ", " $-$ ")
        result = str(result)
        result = esc(result[0].upper() + result[1:]).replace(" \\%", " \\%")
        rows.append([step, result])
    return tabular(P("7.4cm") + P("7cm"), ["Step", "Result"], rows)


def q5_test_metrics():
    d = read("q5_test_metrics")
    head = ("& \\multicolumn{9}{c}{Test partition} & Validation \\\\\n"
            "\\cmidrule(lr){2-10}\\cmidrule(lr){11-11}\n"
            "Model & Macro-F1 & 95\\% CI & Accuracy & \\shortstack{Balanced\\\\acc.} & ROC-AUC & PR-AUC & "
            "\\shortstack{Precision\\\\(yes)} & \\shortstack{Recall\\\\(yes)} & \\shortstack{Recall\\\\(no)} & "
            "Macro-F1 \\\\\n")
    rows = []
    for r in d.itertuples(index=False):
        name = esc(r.model) + (" (selected)" if r.selected == "yes" else "")
        rows.append([name, num(r.test_macro_f1), ci(r.macro_f1_ci95_low, r.macro_f1_ci95_high), num(r.test_accuracy),
                     num(r.test_balanced_acc), num(r.test_roc_auc), num(r.test_pr_auc), num(r.precision_yes),
                     num(r.recall_yes), num(r.recall_no), num(r.val_macro_f1)])
    return tabular("lrcrrrrrrrr", head, rows)


REPORT_TABLES = [environment, q1_audit_summary, q1_audit_columns_report, q1_leakage_demo_report, q1_split_sizes,
                 q1_stratified_vs_random, q1_temporal_validity, q2_search_space, q2_cv_best, q2_val_metrics,
                 q2_val_per_class, q2_imbalance_interventions, q2_error_examples_secondary_report,
                 q3_audit_overview, q3_model_comparison_report, q3_selection_metric_sensitivity,
                 q3_largest_residuals, q3_residuals_by_group, q3_test_metrics, q4_comparison, q4_small_tree_paths,
                 q4_rf_tree_correlation, q5_candidates, q5_cv_summary, q5_robustness_wide, q5_paired_bootstrap,
                 q5_mcda_table, q5_mcda_sensitivity_oat, q5_selection_rule, q5_test_metrics]


def main(out_dir: Path = TABLES) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in REPORT_TABLES:
        (out_dir / f"{f.__name__}.tex").write_text(f())
    print(f"typeset {len(REPORT_TABLES)} report tables in {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else TABLES)
