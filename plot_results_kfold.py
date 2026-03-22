import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns


# ==============================================================================
# UTILIDADES
# ==============================================================================


def load_epoch_metrics(run_dir):
    files = glob.glob(os.path.join(run_dir, "fold_*", "metrics_epoch.csv"))
    dfs = []

    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)

    return dfs


def aggregate_by_epoch(dfs, column):
    max_epochs = max(len(df) for df in dfs)
    values = []

    for epoch in range(max_epochs):
        epoch_vals = []
        for df in dfs:
            if epoch < len(df):
                epoch_vals.append(df.iloc[epoch][column])
        values.append(epoch_vals)

    mean = [np.mean(v) for v in values]
    std = [np.std(v) for v in values]

    return np.array(mean), np.array(std)


def save_plot(x, mean, std, ylabel, title, out_path):
    plt.figure(figsize=(7, 5))
    plt.plot(x, mean, label="Mean")
    plt.fill_between(x, mean - std, mean + std, alpha=0.3)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ==============================================================================
# GRÁFICOS POR ÉPOCA
# ==============================================================================


def plot_epoch_curves(run_dir, out_dir):
    dfs = load_epoch_metrics(run_dir)
    epochs = range(1, len(dfs[0]) + 1)

    for metric, label in [
        ("train_loss", "Train Loss"),
        ("val_loss", "Validation Loss"),
        ("train_acc", "Train Accuracy"),
        ("val_acc", "Validation Accuracy"),
        ("lr", "Learning Rate"),
        ("epoch_time", "Epoch Time (s)"),
    ]:
        mean, std = aggregate_by_epoch(dfs, metric)
        save_plot(
            epochs,
            mean,
            std,
            label,
            f"{label} (Mean ± Std)",
            os.path.join(out_dir, f"{metric}_curve.png"),
        )


# ==============================================================================
# BOXPLOTS E SCATTER
# ==============================================================================


def plot_fold_comparison(run_dir, out_dir):
    fold_files = glob.glob(os.path.join(run_dir, "fold_*", "metrics_fold.csv"))
    rows = []

    for f in fold_files:
        df = pd.read_csv(f)
        rows.append(df.iloc[0])

    df = pd.DataFrame(rows)

    # Boxplot Accuracy
    plt.figure(figsize=(5, 5))
    sns.boxplot(y=df["best_val_acc"])
    plt.title("Best Validation Accuracy per Fold")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "boxplot_accuracy.png"), dpi=300)
    plt.close()

    # Boxplot Loss
    plt.figure(figsize=(5, 5))
    sns.boxplot(y=df["best_val_loss"])
    plt.title("Best Validation Loss per Fold")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "boxplot_loss.png"), dpi=300)
    plt.close()

    # Scatter Time vs Accuracy
    plt.figure(figsize=(6, 5))
    plt.scatter(df["total_time"], df["best_val_acc"])
    plt.xlabel("Total Time (s)")
    plt.ylabel("Best Val Accuracy")
    plt.title("Accuracy vs Time per Fold")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "time_vs_accuracy.png"), dpi=300)
    plt.close()


# ==============================================================================
# CONFUSION MATRIX MÉDIA
# ==============================================================================


def plot_confusion_matrix_mean(run_dir, out_dir):
    pred_files = glob.glob(os.path.join(run_dir, "fold_*", "predictions.csv"))
    cms = []

    for f in pred_files:
        df = pd.read_csv(f)
        cm = confusion_matrix(df["y_true"], df["y_pred"])
        cms.append(cm)

    if not cms:
        print("Nenhum predictions.csv encontrado. Pulando confusion matrix.")
        return

    cm_mean = np.mean(cms, axis=0)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_mean, annot=True, fmt=".1f", cmap="Blues")
    plt.title("Mean Confusion Matrix (K-Fold)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix_mean.png"), dpi=300)
    plt.close()


# ==============================================================================
# MAIN
# ==============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True, help="Path to runs/<run_id>")
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    plot_epoch_curves(args.run_dir, out_dir)
    plot_fold_comparison(args.run_dir, out_dir)
    plot_confusion_matrix_mean(args.run_dir, out_dir)

    print(f"Gráficos salvos em: {out_dir}")


if __name__ == "__main__":
    main()
