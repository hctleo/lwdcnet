import pandas as pd
import matplotlib.pyplot as plt

# Carrega o CSV gerado
df = pd.read_csv("runs/SUA_PASTA_DA_RUN/metrics.csv")

# Plot Loss
plt.figure(figsize=(10, 5))
plt.plot(df["Epoch"], df["Train_Loss"], label="Train Loss")
plt.plot(df["Epoch"], df["Val_Loss"], label="Val Loss")
plt.title("Curva de Loss")
plt.legend()
plt.show()

# Plot Acurácia
plt.figure(figsize=(10, 5))
plt.plot(df["Epoch"], df["Train_Acc"], label="Train Acc")
plt.plot(df["Epoch"], df["Val_Acc"], label="Val Acc")
plt.title("Curva de Acurácia")
plt.legend()
plt.show()
