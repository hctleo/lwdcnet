import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar

# Caminhos
model_csv = "./runs/_proposed_new/test_results_bootsrap_riawelc/test_predictions.csv"
baseline_csv = "./runs/_baseline/test_results_bootsrap/test_predictions.csv"

# Leitura
df_model = pd.read_csv(model_csv)
df_base = pd.read_csv(baseline_csv)

# Checagens
assert len(df_model) == len(df_base)
assert (df_model["y_true"].values == df_base["y_true"].values).all()

# =========================
# WILCOXON
# =========================

prob_cols = {
    0: "prob_Difetto1",
    1: "prob_Difetto2",
    2: "prob_Difetto4",
    3: "prob_NoDifetto",
}

p_model = np.array(
    [df_model.loc[i, prob_cols[y]] for i, y in enumerate(df_model["y_true"])]
)

p_base = np.array(
    [df_base.loc[i, prob_cols[y]] for i, y in enumerate(df_base["y_true"])]
)

stat_w, p_w = wilcoxon(p_model, p_base)

diff = p_model - p_base
print("Wilcoxon")
print("Mediana da diferença:", np.median(diff))
print("Média da diferença  :", np.mean(diff))
print(f"Statistic: {stat_w:.4f}")
print(f"p-value : {p_w:.6e}\n")

# =========================
# MCNEMAR
# =========================

correct_model = df_model["y_pred"].values == df_model["y_true"].values
correct_base = df_base["y_pred"].values == df_base["y_true"].values

not_correct_model = np.logical_not(correct_model)
not_correct_base = np.logical_not(correct_base)

table = [
    [np.sum(correct_model & correct_base), np.sum(correct_model & not_correct_base)],
    [
        np.sum(not_correct_model & correct_base),
        np.sum(not_correct_model & not_correct_base),
    ],
]

result = mcnemar(table, exact=True)  # , correction=True)

print("McNemar")
print("Contingency table:", table)
print(f"Statistic: {result.statistic:.4f}")
print(f"p-value : {result.pvalue:.6e}")

"""
# Exemplo de análise
O modelo proposto apresenta diferenças estatisticamente significativas na atribuição de confiança quando comparado à linha de base, conforme indicado pelo teste de Wilcoxon com sinais ordenados (p = 0,0029). No entanto, o teste de McNemar não revelou diferença significativa nas taxas de erro de classificação (p = 0,37), indicando que ambos os modelos alcançam precisão de classificação comparável no conjunto de teste.
"""
