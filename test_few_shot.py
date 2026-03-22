import os
import argparse
import csv
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn

# ==============================================================================
# 1. REPLICAÇÃO DA ARQUITETURA (MobileNetV2 Custom)
# ==============================================================================


def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = stride == 1 and inp == oup
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))
        layers.extend(
            [
                ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=1000, width_mult=1.0, mode="baseline"):
        super().__init__()
        # Configuração deve ser IDÊNTICA ao treino
        if mode == "baseline":
            inverted_residual_setting = [
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 160, 3, 2],
                [6, 320, 1, 1],
            ]
        else:  # proposed novo
            inverted_residual_setting = [
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 128, 1, 1],
            ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = 512  # 1280 no original
        features = [ConvBNReLU(3, input_channel, stride=2)]
        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, 8)
            for i in range(n):
                features.append(
                    InvertedResidual(
                        input_channel,
                        output_channel,
                        stride=s if i == 0 else 1,
                        expand_ratio=t,
                    )
                )
                input_channel = output_channel
        features.append(ConvBNReLU(input_channel, last_channel, kernel_size=1))
        self.features = nn.Sequential(*features)

        if mode == "baseline":
            self.classifier = nn.Sequential(
                nn.Dropout(0.2), nn.Linear(last_channel, num_classes)
            )
        else:
            # self.classifier = nn.Sequential(
            #     nn.Linear(last_channel, 64),
            #     nn.BatchNorm1d(64),
            #     nn.ReLU(inplace=True),
            #     nn.Dropout(0.2),
            #     nn.Linear(64, num_classes),
            # )
            self.classifier = nn.Sequential(
                nn.Linear(last_channel, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes),
            )

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ==============================================================================
# 2. FUNÇÕES DE AVALIAÇÃO E PLOTAGEM
# ==============================================================================


def plot_confusion_matrix(cm, classes, title, save_path):
    plt.figure(figsize=(10, 8))
    # Normaliza para exibir percentuais nas células se desejar, aqui mantemos contagem bruta com anotação
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes
    )
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def evaluate_runs(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Iniciando Testes em: {device}")

    # --- Configuração do Dataset de Teste ---
    test_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    test_dataset = datasets.ImageFolder(args.test_dir, transform=test_transform)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )
    class_names = test_dataset.classes
    num_classes = len(class_names)

    print(f"Dataset de Teste: {len(test_dataset)} imagens, {num_classes} classes.")
    print(f"Classes: {class_names}")

    # --- Diretório de Saída ---
    experiment_dir = Path(args.experiment_dir)
    output_dir = experiment_dir / "test_results"
    output_dir.mkdir(exist_ok=True)

    # --- Estruturas de Dados ---
    all_metrics = []
    raw_predictions = []
    global_cm = np.zeros((num_classes, num_classes), dtype=int)

    # Encontrar as pastas "Run_XX"
    run_folders = sorted(
        [
            d
            for d in experiment_dir.iterdir()
            if d.is_dir() and d.name.startswith("Run_")
        ]
    )

    if not run_folders:
        print("Nenhuma pasta 'Run_XX' encontrada no diretório especificado.")
        return

    # ================= LOOP PELAS RUNS =================
    for run_folder in run_folders:
        run_id = run_folder.name
        model_path = run_folder / "best_model.pth"

        if not model_path.exists():
            print(f"Pulinando {run_id}: best_model.pth não encontrado.")
            continue

        print(f"\nAvaliando {run_id}...")

        # Carregar Modelo
        model = MobileNetV2(num_classes=num_classes, mode=args.mode).to(device)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        y_true = []
        y_pred = []
        y_probs = []  # Probabilidades para ROC-AUC

        # Inferência
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)

                # Obter predições e probabilidades
                _, preds = torch.max(outputs, 1)
                probs = torch.nn.functional.softmax(outputs, dim=1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
                y_probs.extend(probs.cpu().numpy())

        # Conversão para numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_probs = np.array(y_probs)

        # --- Cálculo das Métricas ---

        # 1. Métricas Padrão (Macro)
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        mcc = matthews_corrcoef(y_true, y_pred)

        # 2. ROC-AUC (One-vs-Rest)
        # Binarizar labels para multiclasse
        try:
            y_true_bin = label_binarize(y_true, classes=range(num_classes))
            # Se for binário (2 classes), label_binarize retorna apenas 1 coluna, precisamos tratar
            if num_classes == 2 and y_true_bin.shape[1] == 1:
                # Para binary classification, roc_auc_score espera probabilidades da classe positiva
                # y_probs[:, 1] é a prob da classe 1
                auc_macro = roc_auc_score(y_true, y_probs[:, 1])
                auc_weighted = auc_macro  # Igual para binário balanceado ou simples
            else:
                auc_macro = roc_auc_score(
                    y_true_bin, y_probs, multi_class="ovr", average="macro"
                )
                auc_weighted = roc_auc_score(
                    y_true_bin, y_probs, multi_class="ovr", average="weighted"
                )
        except Exception as e:
            print(f"Aviso: Erro ao calcular ROC-AUC para {run_id}: {e}")
            auc_macro = 0.0
            auc_weighted = 0.0

        # Matriz de Confusão
        cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))

        # Salvar métricas da Run
        metrics_dict = {
            "Run": run_id,
            "Accuracy": acc,
            "Precision_Macro": precision,
            "Recall_Macro": recall,
            "F1_Macro": f1,
            "MCC": mcc,
            "AUC_Macro": auc_macro,
            "AUC_Weighted": auc_weighted,
        }
        all_metrics.append(metrics_dict)

        # Salvar predições brutas (Para estatística)
        for idx, (true, pred) in enumerate(zip(y_true, y_pred)):
            img_path = test_dataset.samples[idx][0]
            img_name = os.path.basename(img_path)
            raw_predictions.append(
                {
                    "Run": run_id,
                    "Image_Name": img_name,
                    "True_Label": class_names[true],
                    "Pred_Label": class_names[pred],
                    "Correct": 1 if true == pred else 0,
                }
            )

        # Atualizar Matriz Global
        global_cm += cm

        # Plot Matriz da Run Individual
        plot_confusion_matrix(
            cm,
            class_names,
            f"Confusion Matrix - {run_id}",
            output_dir / f"cm_{run_id}.png",
        )

    # ================= CONSOLIDAÇÃO DOS RESULTADOS =================

    # 1. DataFrame de Métricas por Run
    df_metrics = pd.DataFrame(all_metrics)
    df_metrics.to_csv(output_dir / "metrics_per_run.csv", index=False)

    # 2. Estatísticas Globais (Média e Desvio Padrão)
    # Calculamos mean e std para todas as colunas numéricas
    stats = (
        df_metrics.drop(columns=["Run"]).agg(["mean", "std", "min", "max"]).transpose()
    )
    stats.to_csv(output_dir / "metrics_summary_global.csv")

    # 3. Relatório Formatado (Texto Simples com Média ± DP)
    print("\n" + "=" * 50)
    print("RELATÓRIO FINAL (Média ± Std)")
    print("=" * 50)

    with open(output_dir / "final_report_with_std.txt", "w") as f:
        f.write("RELATÓRIO FINAL CONSOLIDADO\n")
        f.write("===========================\n\n")
        for metric in stats.index:
            mean_val = stats.loc[metric, "mean"]
            std_val = stats.loc[metric, "std"]
            line = f"{metric:15s}: {mean_val:.4f} ± {std_val:.4f}"
            print(line)
            f.write(line + "\n")

        # Melhor Run
        best_run = df_metrics.loc[df_metrics["F1_Macro"].idxmax()]
        f.write("\n---------------------------\n")
        f.write(f"Melhor Run (critério: F1 Macro): {best_run['Run']}\n")
        f.write(f"Acc: {best_run['Accuracy']:.4f}\n")
        f.write(f"F1:  {best_run['F1_Macro']:.4f}\n")
        f.write(f"AUC: {best_run['AUC_Macro']:.4f}\n")

    # 4. Salvar Predições Brutas (CSV gigante)
    df_raw = pd.DataFrame(raw_predictions)
    df_raw.to_csv(output_dir / "raw_predictions_for_statistics.csv", index=False)

    # 5. Plot Matriz de Confusão Global (Soma de todas as runs)
    global_cm_norm = global_cm.astype("float") / global_cm.sum(axis=1)[:, np.newaxis]

    # Versão Contagem
    plot_confusion_matrix(
        global_cm,
        class_names,
        "Global Confusion Matrix (Sum All Runs)",
        output_dir / "cm_global_counts.png",
    )

    # Versão Normalizada
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        global_cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Global Confusion Matrix (Normalized)")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_dir / "cm_global_normalized.png")
    plt.close()

    # 6. Boxplots das Métricas (Adicionando AUC aos plots)
    plt.figure(figsize=(14, 7))
    melted_df = df_metrics.melt(id_vars=["Run"], var_name="Metric", value_name="Score")
    sns.boxplot(
        x="Metric",
        y="Score",
        data=melted_df,
        hue="Metric",
        palette="Set3",
        legend=False,
    )
    sns.stripplot(x="Metric", y="Score", data=melted_df, color="black", alpha=0.5)
    plt.title("Distribution of Metrics across Runs (Stability Analysis)")
    plt.xticks(rotation=45)
    plt.ylim(0, 1.05)
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_boxplot.png")
    plt.close()

    print(f"\nResultados completos salvos em: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script de Teste e Estatística para Few-Shot"
    )
    parser.add_argument(
        "--experiment_dir",
        required=True,
        help="Pasta criada pelo treino (ex: runs_fewshot/baseline_fs_50shot...)",
    )
    parser.add_argument(
        "--test_dir",
        required=True,
        help="Pasta contendo o dataset de teste (ex: dataset/test)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="baseline",
        choices=["baseline", "proposed"],
        help="Mesmo modo usado no treino",
    )
    parser.add_argument("--batch_size", type=int, default=32)

    args = parser.parse_args()

    if not os.path.exists(args.experiment_dir):
        print(f"Erro: Diretório do experimento não encontrado: {args.experiment_dir}")
    elif not os.path.exists(args.test_dir):
        print(f"Erro: Diretório de teste não encontrado: {args.test_dir}")
    else:
        evaluate_runs(args)
