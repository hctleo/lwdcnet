# import numpy as np
# import pandas as pd

# from sklearn.metrics import (
#     accuracy_score,
#     precision_recall_fscore_support,
#     matthews_corrcoef,
#     roc_auc_score,
# )
# from sklearn.preprocessing import label_binarize


# def compute_metrics_from_predictions_csv(csv_path: str) -> dict:
#     df = pd.read_csv(csv_path)

#     # --- y_true / y_pred ---
#     if "y_true" not in df.columns or "y_pred" not in df.columns:
#         raise ValueError("CSV precisa ter colunas 'y_true' e 'y_pred'.")

#     y_true = df["y_true"].to_numpy(dtype=int)
#     y_pred = df["y_pred"].to_numpy(dtype=int)

#     # --- Probabilidades ---
#     prob_cols = [c for c in df.columns if c.startswith("prob_")]
#     if len(prob_cols) == 0:
#         raise ValueError(
#             "CSV precisa ter colunas de probabilidade no formato 'prob_<classe>'."
#         )

#     # Garante ordem consistente (opcional, mas bom)
#     prob_cols = sorted(prob_cols)

#     y_probs = df[prob_cols].to_numpy(dtype=float)
#     num_classes = y_probs.shape[1]

#     # --- Métricas base ---
#     acc = accuracy_score(y_true, y_pred)
#     precision, recall, f1, _ = precision_recall_fscore_support(
#         y_true, y_pred, average="macro", zero_division=0
#     )
#     mcc = matthews_corrcoef(y_true, y_pred)

#     # --- AUC (OvR) ---
#     # Observação: AUC pode falhar se em y_true faltar alguma classe
#     try:
#         y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

#         if num_classes == 2:
#             # Para binário, roc_auc_score espera score da classe positiva
#             # Atenção: isso assume que a classe positiva é o índice 1.
#             auc_macro = roc_auc_score(y_true, y_probs[:, 1])
#             auc_weighted = auc_macro
#         else:
#             auc_macro = roc_auc_score(
#                 y_true_bin, y_probs, multi_class="ovr", average="macro"
#             )
#             auc_weighted = roc_auc_score(
#                 y_true_bin, y_probs, multi_class="ovr", average="weighted"
#             )
#     except Exception:
#         auc_macro = 0.0
#         auc_weighted = 0.0

#     return {
#         "Accuracy": acc,
#         "Precision_Macro": precision,
#         "Recall_Macro": recall,
#         "F1_Macro": f1,
#         "MCC": mcc,
#         "AUC_Macro": auc_macro,
#         "AUC_Weighted": auc_weighted,
#         "prob_cols": prob_cols,  # útil pra debug/registro
#     }


# if __name__ == "__main__":
#     csv_path = "./runs_kfold/proposed_2026-01-04_17-25-57/test_results_kfold_w_performance/predictions_fold_9.csv"

#     metrics = compute_metrics_from_predictions_csv(csv_path)

#     print(f"Accuracy       : {metrics['Accuracy']:.4f}")
#     print(f"Precision_Macro: {metrics['Precision_Macro']:.4f}")
#     print(f"Recall_Macro   : {metrics['Recall_Macro']:.4f}")
#     print(f"F1_Macro       : {metrics['F1_Macro']:.4f}")
#     print(f"MCC            : {metrics['MCC']:.4f}")
#     print(f"AUC_Macro      : {metrics['AUC_Macro']:.4f}")
#     print(f"AUC_Weighted   : {metrics['AUC_Weighted']:.4f}")


import os
import glob
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    roc_auc_score,
)

# ======================================================================================
# Config: coloque aqui as duas pastas "run" (a pasta que contém test_results_kfold_w_performance/)
# Ex:
# baseline_dir = "./runs_kfold/baseline_2026-01-04_02-55-56"
# proposed_dir = "./runs_kfold/proposed_2026-01-04_17-25-57"
# ======================================================================================
baseline_dir = "./runs_kfold/baseline_2026-01-04_02-55-56"
proposed_dir = "./runs_kfold/proposed_2026-01-10_13-09-16"

SUBDIR = "test_results_kfold_w_performance"
TOP_K = 5
SORT_BY = (
    "Accuracy"  # critério para "5 melhores": "Accuracy" (padrão) ou "F1_Macro" etc.
)
PRINT_ALL10 = True  # se quiser também imprimir o resumo com 10 folds
DECIMALS = 4  # casas na impressão (média e std)


def _find_fold_files(run_dir: str):
    pattern = os.path.join(run_dir, SUBDIR, "predictions_fold_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo encontrado em: {pattern}")
    return files


def _compute_fold_metrics(csv_path: str) -> dict:
    df = pd.read_csv(csv_path)

    # Esperado: colunas y_true, y_pred, e prob_* (ex: prob_Difetto1, ...)
    if "y_true" not in df.columns or "y_pred" not in df.columns:
        raise ValueError(f"Arquivo {csv_path} não tem colunas y_true/y_pred.")

    y_true = df["y_true"].to_numpy()
    y_pred = df["y_pred"].to_numpy()

    # Métricas base
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    mcc = matthews_corrcoef(y_true, y_pred)

    # AUC (multiclasse OVR) usando colunas prob_* na ordem em que aparecem no CSV
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    auc_macro = np.nan
    auc_weighted = np.nan

    if len(prob_cols) >= 2:
        y_score = df[prob_cols].to_numpy()

        # Garante labels consistentes com as colunas de probabilidade:
        # assumimos que as probabilidades foram salvas na ordem das classes (0..C-1)
        num_classes = y_score.shape[1]
        labels = list(range(num_classes))

        try:
            auc_macro = roc_auc_score(
                y_true, y_score, multi_class="ovr", average="macro", labels=labels
            )
            auc_weighted = roc_auc_score(
                y_true, y_score, multi_class="ovr", average="weighted", labels=labels
            )
        except Exception:
            # Pode falhar se um fold não tiver amostras de alguma classe, etc.
            auc_macro = np.nan
            auc_weighted = np.nan

    fold_id = os.path.splitext(os.path.basename(csv_path))[0].replace(
        "predictions_", ""
    )
    return {
        "fold": fold_id,
        "Accuracy": acc,
        "Precision_Macro": prec,
        "Recall_Macro": rec,
        "F1_Macro": f1,
        "MCC": mcc,
        "AUC_Macro": auc_macro,
        "AUC_Weighted": auc_weighted,
        "file": csv_path,
    }


def _mean_std(values: np.ndarray):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(values.mean()), float(values.std(ddof=1))


def _format_block(name: str, df_metrics: pd.DataFrame, decimals=4) -> str:
    lines = [f"{name} (n={len(df_metrics)})"]
    keys = [
        "Accuracy",
        "Precision_Macro",
        "Recall_Macro",
        "F1_Macro",
        "MCC",
        "AUC_Macro",
        "AUC_Weighted",
    ]
    for k in keys:
        m, s = _mean_std(df_metrics[k].to_numpy())
        if np.isnan(m):
            lines.append(f"{k:<15}: NaN ± NaN")
        else:
            lines.append(f"{k:<15}: {m:.{decimals}f} ± {s:.{decimals}f}")
    return "\n".join(lines)


def summarize_run(
    run_dir: str, run_name: str, top_k=5, sort_by="Accuracy", print_all10=True
):
    files = _find_fold_files(run_dir)
    rows = [_compute_fold_metrics(f) for f in files]
    dfm = pd.DataFrame(rows)

    # Ordena e pega Top-K
    if sort_by not in dfm.columns:
        raise ValueError(f"SORT_BY='{sort_by}' não existe. Opções: {list(dfm.columns)}")

    dfm_sorted = dfm.sort_values(sort_by, ascending=False).reset_index(drop=True)
    df_top = dfm_sorted.head(top_k).copy()

    # Blocos formatados
    block_top = _format_block(
        f"{run_name} - TOP {top_k} por {sort_by}", df_top, decimals=DECIMALS
    )
    out = [block_top, "", "Top folds selecionados:"]
    for _, r in df_top.iterrows():
        out.append(
            f"  - {r['fold']}: {sort_by}={r[sort_by]:.{DECIMALS}f} | {os.path.basename(r['file'])}"
        )

    # (Opcional) resumo de todos os 10 folds
    block_all = ""
    if print_all10:
        block_all = _format_block(f"{run_name} - ALL 10 folds", dfm, decimals=DECIMALS)
        out += ["", block_all]

    # Salva em txt dentro da run
    txt_top = os.path.join(run_dir, "summary_top5_metrics.txt")
    with open(txt_top, "w", encoding="utf-8") as f:
        f.write(block_top + "\n\n")
        f.write("Top folds selecionados:\n")
        for _, r in df_top.iterrows():
            f.write(
                f"- {r['fold']}: {sort_by}={r[sort_by]:.{DECIMALS}f} | {r['file']}\n"
            )

    if print_all10:
        txt_all = os.path.join(run_dir, "summary_all10_metrics.txt")
        with open(txt_all, "w", encoding="utf-8") as f:
            f.write(block_all + "\n")

    return "\n".join(out)


print(
    summarize_run(
        baseline_dir, "BASELINE", top_k=TOP_K, sort_by=SORT_BY, print_all10=PRINT_ALL10
    )
)
print("\n" + "=" * 80 + "\n")
print(
    summarize_run(
        proposed_dir, "PROPOSED", top_k=TOP_K, sort_by=SORT_BY, print_all10=PRINT_ALL10
    )
)
