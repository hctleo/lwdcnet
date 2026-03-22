import pandas as pd
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize

# ============
# 1) Carregar
# ============
csv_path = (
    "./runs/2026-01-10_01-14-23/test_results_new_base/test_predictions.csv"  # ajuste
)
df = pd.read_csv(csv_path)

# Ajuste aqui se seus labels mudarem
prob_cols = ["prob_Difetto1", "prob_Difetto2", "prob_Difetto4", "prob_NoDifetto"]
class_names = ["Difetto1", "Difetto2", "Difetto4", "NoDifetto"]
# Mapeamento: índice 0->Difetto1, 1->Difetto2, 2->Difetto4, 3->NoDifetto
# (isso precisa bater com seu treino)
id2name = dict(enumerate(class_names))

# Tipos
df["y_true"] = df["y_true"].astype(int)
df["y_pred"] = df["y_pred"].astype(int)

# ==========================
# 2) Checagens de sanidade
# ==========================
print("N:", len(df))
print("Classes em y_true:", sorted(df["y_true"].unique().tolist()))
print("Classes em y_pred:", sorted(df["y_pred"].unique().tolist()))

# Soma das probabilidades ~ 1?
probs = df[prob_cols].to_numpy(dtype=float)
row_sums = probs.sum(axis=1)
print("\nProb sum stats:", row_sums.min(), row_sums.mean(), row_sums.max())

# y_pred bate com argmax das probs?
argmax_pred = probs.argmax(axis=1)
agree = (argmax_pred == df["y_pred"].to_numpy()).mean()
print("y_pred == argmax(prob) agreement:", agree)

# ==========================
# 3) Métricas de classificação
# ==========================
y_true = df["y_true"].to_numpy()
y_pred = df["y_pred"].to_numpy()

print("\nAccuracy:", accuracy_score(y_true, y_pred))
print("\nConfusion matrix (rows=true, cols=pred):")
print(confusion_matrix(y_true, y_pred))

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=[id2name[i] for i in range(len(class_names))],
        digits=4,
        zero_division=0,
    )
)

# ======================================================
# 4) ROC-AUC e PR-AUC multiclasse (OvR) usando PROBS
# ======================================================
# Importante: AUC/PR precisam de scores/probabilidades, não de y_pred
classes_present = np.unique(y_true)
K = len(class_names)

# Binariza em K classes (garante shape NxK mesmo se alguma classe não existir)
Y = label_binarize(y_true, classes=list(range(K)))

# ROC-AUC (OvR) - macro e weighted
# Observação: se uma classe não existir em y_true, o roc_auc_score pode falhar.
# Então calculamos por classe presente e depois agregamos.
per_class_roc = {}
per_class_pr = {}

for c in range(K):
    if np.sum(Y[:, c]) == 0 or np.sum(Y[:, c]) == len(Y):
        # sem positivos ou sem negativos -> AUC não definido
        per_class_roc[c] = np.nan
        per_class_pr[c] = np.nan
        continue
    per_class_roc[c] = roc_auc_score(Y[:, c], probs[:, c])
    per_class_pr[c] = average_precision_score(Y[:, c], probs[:, c])

print("\nPer-class ROC-AUC:")
for c in range(K):
    print(f"  {id2name[c]}: {per_class_roc[c]}")

print("\nPer-class PR-AUC (Average Precision):")
for c in range(K):
    print(f"  {id2name[c]}: {per_class_pr[c]}")

# Agregações (ignorando NaN)
roc_vals = np.array([per_class_roc[c] for c in range(K)], dtype=float)
pr_vals = np.array([per_class_pr[c] for c in range(K)], dtype=float)
macro_roc = np.nanmean(roc_vals)
macro_pr = np.nanmean(pr_vals)

# Weighted por suporte (n de positivos por classe)
support = Y.sum(axis=0).astype(float)  # positivos por classe
weighted_roc = np.nansum(roc_vals * support) / np.nansum(support[np.isfinite(roc_vals)])
weighted_pr = np.nansum(pr_vals * support) / np.nansum(support[np.isfinite(pr_vals)])

print("\nROC-AUC macro:", macro_roc)
print("ROC-AUC weighted:", weighted_roc)
print("PR-AUC macro:", macro_pr)
print("PR-AUC weighted:", weighted_pr)

# ======================================================
# 5) Diagnóstico do "por que AUC pode ser 1.0"
#    Checa min(score positivo) vs max(score negativo)
# ======================================================
print("\nSe min_pos_score > max_neg_score então AUC=1.0 (ranking perfeito).")
for c in range(K):
    pos = probs[y_true == c, c]
    neg = probs[y_true != c, c]
    if len(pos) == 0 or len(neg) == 0:
        print(f"  {id2name[c]}: sem pos ou sem neg no fold -> n/a")
        continue
    min_pos = pos.min()
    max_neg = neg.max()
    print(
        f"  {id2name[c]}: min_pos={min_pos:.6f} | max_neg={max_neg:.6f} | gap={min_pos - max_neg:.6f}"
    )

# =========================================
# 6) Erros: ver os mais críticos
# =========================================
errs = df[df["y_true"] != df["y_pred"]].copy()
print("\n#Erros:", len(errs))

if len(errs) > 0:
    # "confiança no errado": prob da classe predita
    errs["p_pred"] = errs.apply(lambda r: r[prob_cols[int(r["y_pred"])]], axis=1)
    # "quanto ele deu pra classe correta"
    errs["p_true"] = errs.apply(lambda r: r[prob_cols[int(r["y_true"])]], axis=1)
    errs["margin"] = errs["p_pred"] - errs["p_true"]

    errs = errs.sort_values("margin", ascending=False)
    show_cols = ["y_true", "y_pred", "p_true", "p_pred", "margin"] + prob_cols
    print("\nTop-20 erros com maior margem (mais 'confiantes' no errado):")
    print(errs[show_cols].head(20).to_string(index=False))
