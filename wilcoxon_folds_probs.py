#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    log_loss,
)
from scipy.stats import wilcoxon


# -----------------------------
# Helpers
# -----------------------------


def safe_mkdir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def infer_prob_columns(df: pd.DataFrame) -> list[str]:
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    if not prob_cols:
        raise ValueError("Nenhuma coluna 'prob_*' encontrada no CSV.")
    # Ordena por nome (estável) mas mantém a ordem original se já estiver
    # no padrão desejado (Difetto1, Difetto2, Difetto4, NoDifetto).
    # Vamos preferir a ordem no arquivo para evitar desalinhar com y_true/y_pred.
    return prob_cols


def validate_labels(y: np.ndarray, n_classes: int) -> None:
    uniq = np.unique(y)
    if not np.issubdtype(uniq.dtype, np.integer):
        # tenta converter
        try:
            uniq_int = np.unique(y.astype(int))
            uniq = uniq_int
        except Exception:
            raise ValueError(f"y contém valores não-inteiros: {uniq[:20]}")
    if uniq.min() < 0 or uniq.max() >= n_classes:
        raise ValueError(
            f"Labels fora do range [0, {n_classes-1}]. "
            f"Encontrado min={uniq.min()}, max={uniq.max()}."
        )


def brier_multiclass(y_true: np.ndarray, proba: np.ndarray) -> float:
    """
    Brier score multi-classe: média do somatório (p_k - y_k)^2.
    Equivalente a mean(sum((proba - onehot)^2)).
    """
    n = y_true.shape[0]
    k = proba.shape[1]
    oh = np.zeros((n, k), dtype=np.float64)
    oh[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((proba - oh) ** 2, axis=1)))


def rank_biserial_from_diffs(diffs: np.ndarray) -> float:
    """
    Rank-biserial correlation a partir das diferenças pareadas.
    +1: todas diferenças > 0; -1: todas < 0.
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    diffs = diffs[diffs != 0]
    n = diffs.size
    if n == 0:
        return 0.0

    ranks = pd.Series(np.abs(diffs)).rank(method="average").to_numpy()
    w_plus = ranks[diffs > 0].sum()
    w_minus = ranks[diffs < 0].sum()
    denom = n * (n + 1) / 2.0
    return float((w_plus - w_minus) / denom)


def load_fold_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    df = pd.read_csv(path)

    required = {"y_true", "y_pred"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"CSV {path} não tem colunas obrigatórias {required}. "
            f"Colunas encontradas: {list(df.columns)[:30]}"
        )
    return df


def compute_metrics_from_df(df: pd.DataFrame) -> dict:
    y_true = df["y_true"].to_numpy()
    y_pred = df["y_pred"].to_numpy()

    prob_cols = infer_prob_columns(df)
    proba = df[prob_cols].to_numpy(dtype=np.float64)

    # Sanitiza probabilidades
    eps = 1e-15
    proba = np.clip(proba, eps, 1.0 - eps)
    proba = proba / proba.sum(axis=1, keepdims=True)

    n_classes = proba.shape[1]
    validate_labels(y_true.astype(int), n_classes)
    validate_labels(y_pred.astype(int), n_classes)

    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # LogLoss multi-classe
    ll = log_loss(y_true, proba, labels=list(range(n_classes)))

    # Brier multi-classe
    bs = brier_multiclass(y_true, proba)

    # Per-class PRF
    prec, rec, f1c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), zero_division=0
    )

    per_class = []
    for i in range(n_classes):
        per_class.append(
            {
                "class_id": i,
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1c[i]),
                "support": int(sup[i]),
            }
        )

    return {
        "n": int(len(df)),
        "acc": float(acc),
        "balanced_acc": float(bacc),
        "f1_macro": float(f1m),
        "logloss": float(ll),
        "brier": float(bs),
        "prob_cols": prob_cols,  # para mapear nomes no relatório
        "per_class": per_class,
    }


def wilcoxon_paired(
    x: np.ndarray, y: np.ndarray, alternative: str
) -> tuple[float, float]:
    """
    x, y: arrays pareados (proposed vs baseline)
    alternative: 'greater' se x>y; 'less' se x<y; 'two-sided'
    """
    stat, p = wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
    return float(stat), float(p)


# -----------------------------
# Main
# -----------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--baseline_dir",
        required=True,
        help="Diretório com predictions_fold_*.csv do baseline",
    )
    ap.add_argument(
        "--proposed_dir",
        required=True,
        help="Diretório com predictions_fold_*.csv do proposto",
    )
    ap.add_argument(
        "--folds", type=int, default=10, help="Número de folds (default: 10)"
    )
    ap.add_argument("--out_dir", default="./wilcoxon_kfold_out", help="Pasta de saída")
    args = ap.parse_args()

    safe_mkdir(args.out_dir)

    rows = []
    per_class_rows = []

    prob_cols_ref = None

    for i in range(1, args.folds + 1):
        b_path = os.path.join(args.baseline_dir, f"predictions_fold_{i}.csv")
        p_path = os.path.join(args.proposed_dir, f"predictions_fold_{i}.csv")

        df_b = load_fold_csv(b_path)
        df_p = load_fold_csv(p_path)

        mb = compute_metrics_from_df(df_b)
        mp = compute_metrics_from_df(df_p)

        # Garante consistência de classes (mesmas colunas prob_*)
        if prob_cols_ref is None:
            prob_cols_ref = mb["prob_cols"]
        if mb["prob_cols"] != prob_cols_ref or mp["prob_cols"] != prob_cols_ref:
            raise ValueError(
                f"Ordem/nomes das colunas prob_* diferem entre folds/modelos.\n"
                f"Ref: {prob_cols_ref}\n"
                f"Baseline fold {i}: {mb['prob_cols']}\n"
                f"Proposed fold {i}: {mp['prob_cols']}"
            )

        fold_name = f"fold_{i}"

        rows.append(
            {
                "Fold": fold_name,
                "n_samples": mb["n"],
                "baseline_acc": mb["acc"],
                "proposed_acc": mp["acc"],
                "baseline_balanced_acc": mb["balanced_acc"],
                "proposed_balanced_acc": mp["balanced_acc"],
                "baseline_f1_macro": mb["f1_macro"],
                "proposed_f1_macro": mp["f1_macro"],
                "baseline_logloss": mb["logloss"],
                "proposed_logloss": mp["logloss"],
                "baseline_brier": mb["brier"],
                "proposed_brier": mp["brier"],
            }
        )

        # per-class (por fold e por modelo)
        class_names = [c.replace("prob_", "") for c in prob_cols_ref]
        for cls in mb["per_class"]:
            per_class_rows.append(
                {
                    "Fold": fold_name,
                    "Model": "baseline",
                    "Class_ID": cls["class_id"],
                    "Class_Name": class_names[cls["class_id"]],
                    "Precision": cls["precision"],
                    "Recall": cls["recall"],
                    "F1": cls["f1"],
                    "Support": cls["support"],
                }
            )
        for cls in mp["per_class"]:
            per_class_rows.append(
                {
                    "Fold": fold_name,
                    "Model": "proposed",
                    "Class_ID": cls["class_id"],
                    "Class_Name": class_names[cls["class_id"]],
                    "Precision": cls["precision"],
                    "Recall": cls["recall"],
                    "F1": cls["f1"],
                    "Support": cls["support"],
                }
            )

    df = pd.DataFrame(rows).sort_values("Fold")
    df_per_class = pd.DataFrame(per_class_rows).sort_values(
        ["Fold", "Model", "Class_ID"]
    )

    # Diferenças (proposed - baseline)
    for m in ["acc", "balanced_acc", "f1_macro"]:
        df[f"diff_{m}"] = df[f"proposed_{m}"] - df[f"baseline_{m}"]
    for m in ["logloss", "brier"]:
        df[f"diff_{m}"] = (
            df[f"proposed_{m}"] - df[f"baseline_{m}"]
        )  # menor é melhor, então dif<0 é bom

    out_csv = os.path.join(args.out_dir, "kfold_metrics_comparison.csv")
    out_per_class_csv = os.path.join(args.out_dir, "kfold_per_class_metrics.csv")
    df.to_csv(out_csv, index=False)
    df_per_class.to_csv(out_per_class_csv, index=False)

    # Wilcoxon por métrica
    report_lines = []
    report_lines.append("K-Fold Metrics Comparison (Baseline vs Proposed)")
    report_lines.append(f"Folds: {args.folds}")
    report_lines.append(
        "Classes (prob_* order): "
        + ", ".join([c.replace("prob_", "") for c in prob_cols_ref])
    )
    report_lines.append("")

    def summarize(series: pd.Series) -> tuple[float, float]:
        return float(series.mean()), float(series.std(ddof=1))

    # métricas maiores-melhor
    higher_better = ["acc", "balanced_acc", "f1_macro"]
    # métricas menores-melhor
    lower_better = ["logloss", "brier"]

    report_lines.append("Per-fold summary (mean ± std):")
    for m in higher_better + lower_better:
        b_mean, b_std = summarize(df[f"baseline_{m}"])
        p_mean, p_std = summarize(df[f"proposed_{m}"])
        d_mean, d_std = summarize(df[f"diff_{m}"])
        report_lines.append(
            f"- {m}: baseline={b_mean:.6f} ± {b_std:.6f} | proposed={p_mean:.6f} ± {p_std:.6f} | diff(P-B)={d_mean:.6f} ± {d_std:.6f}"
        )
    report_lines.append("")

    report_lines.append("Wilcoxon signed-rank test (paired by fold):")
    for m in higher_better:
        x = df[f"proposed_{m}"].to_numpy()
        y = df[f"baseline_{m}"].to_numpy()
        stat_g, p_g = wilcoxon_paired(
            x, y, alternative="greater"
        )  # proposed > baseline
        stat_t, p_t = wilcoxon_paired(x, y, alternative="two-sided")
        diffs = x - y
        rbc = rank_biserial_from_diffs(diffs)
        report_lines.append(
            f"- {m}: one-sided (proposed > baseline) stat={stat_g:.4f}, p={p_g:.6g} | two-sided p={p_t:.6g} | rank-biserial={rbc:.4f}"
        )

    for m in lower_better:
        x = df[f"proposed_{m}"].to_numpy()
        y = df[f"baseline_{m}"].to_numpy()
        stat_l, p_l = wilcoxon_paired(
            x, y, alternative="less"
        )  # proposed < baseline (melhor)
        stat_t, p_t = wilcoxon_paired(x, y, alternative="two-sided")
        diffs = x - y
        rbc = rank_biserial_from_diffs(diffs)
        report_lines.append(
            f"- {m}: one-sided (proposed < baseline) stat={stat_l:.4f}, p={p_l:.6g} | two-sided p={p_t:.6g} | rank-biserial={rbc:.4f}"
        )

    report_lines.append("")
    report_lines.append("Notes:")
    report_lines.append(
        "- Wilcoxon is applied over folds (n=K), not over images, to respect the CV experimental unit."
    )
    report_lines.append(
        "- For logloss/brier, negative diff(P-B) indicates improvement (lower is better)."
    )

    out_txt = os.path.join(args.out_dir, "wilcoxon_report.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"Saved: {out_csv}")
    print(f"Saved: {out_per_class_csv}")
    print(f"Saved: {out_txt}")


if __name__ == "__main__":
    main()
