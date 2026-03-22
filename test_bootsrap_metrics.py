import os
import argparse
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Imports para métricas
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.utils import resample
from sklearn.preprocessing import label_binarize

# ==============================================================================
# 1. ARQUITETURA MOBILENETV2 (Inalterada)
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
        super(ConvBNReLU, self).__init__(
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
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup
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
    def __init__(
        self, num_classes=1000, width_mult=1.0, inverted_residual_setting=None
    ):
        super(MobileNetV2, self).__init__()
        if inverted_residual_setting is None:
            self.inverted_residual_setting = [
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 128, 1, 1],
                # [6, 320, 1, 1],
            ]
        else:
            self.inverted_residual_setting = inverted_residual_setting

        input_channel = _make_divisible(32 * width_mult, 8)
        self.last_channel = (
            _make_divisible(1280 * width_mult, 8) if width_mult > 1.0 else 512
        )
        features = [ConvBNReLU(3, input_channel, stride=2)]

        for t, c, n, s in self.inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(
                    InvertedResidual(
                        input_channel, output_channel, stride, expand_ratio=t
                    )
                )
                input_channel = output_channel

        features.append(ConvBNReLU(input_channel, self.last_channel, kernel_size=1))
        self.features = nn.Sequential(*features)

        # Classificador (Baseline) - Verifique se é o mesmo do treino!
        # self.classifier = nn.Sequential(
        #     nn.Dropout(0.2),
        #     nn.Linear(self.last_channel, num_classes),
        # )

        self.classifier = nn.Sequential(
            nn.Linear(self.last_channel, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ==============================================================================
# 2. FUNÇÕES AUXILIARES (BOOTSTRAP E PLOT)
# ==============================================================================


def plot_confusion_matrix_heatmap(cm, classes, save_path):
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes
    )
    plt.title("Matriz de Confusão")
    plt.ylabel("Verdadeiro")
    plt.xlabel("Predito")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def run_bootstrap_per_class(y_true, y_pred, classes, n_iterations=1000):
    """
    Calcula média e desvio padrão de Precision, Recall e F1 PARA CADA CLASSE.
    """
    print(
        f"\n[Calculando] Bootstrapping por classe ({n_iterations} iterações)... aguarde."
    )

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n_classes = len(classes)
    labels_idx = np.arange(n_classes)  # IDs numéricos das classes

    # Dicionário para guardar histórico de métricas
    # Ex: metrics_history['Precision'] será uma matriz (n_iterations x n_classes)
    metrics_history = {"Precision": [], "Recall": [], "F1-Score": []}

    # Loop de Bootstrap
    for i in range(n_iterations):
        # Sorteia índices com reposição
        indices = resample(np.arange(len(y_true)), replace=True)
        cw_true = y_true[indices]
        cw_pred = y_pred[indices]

        # Calcula métricas para todas as classes de uma vez (retorna array)
        # zero_division=0 evita erro se uma classe não for sorteada no bootstrap
        p = precision_score(
            cw_true, cw_pred, average=None, labels=labels_idx, zero_division=0
        )
        r = recall_score(
            cw_true, cw_pred, average=None, labels=labels_idx, zero_division=0
        )
        f = f1_score(cw_true, cw_pred, average=None, labels=labels_idx, zero_division=0)

        metrics_history["Precision"].append(p)
        metrics_history["Recall"].append(r)
        metrics_history["F1-Score"].append(f)

    # Processa os resultados para criar DataFrame final
    results_list = []

    for i, class_name in enumerate(classes):
        row_dict = {"Classe": class_name}

        for metric_name, values_matrix in metrics_history.items():
            values_matrix = np.array(values_matrix)  # shape: (n_iterations, n_classes)
            class_values = values_matrix[:, i]  # Pega coluna da classe atual

            mean = np.mean(class_values)
            std = np.std(class_values)

            row_dict[metric_name] = f"{mean:.4f} ± {std:.4f}"

        results_list.append(row_dict)

    return pd.DataFrame(results_list)


def run_global_metrics_bootstrap(y_true, y_pred, n_iterations=1000):
    """Calcula apenas Acurácia Global e MCC com Bootstrap"""
    acc_list = []
    mcc_list = []
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    for _ in range(n_iterations):
        indices = resample(np.arange(len(y_true)), replace=True)
        cw_true = y_true[indices]
        cw_pred = y_pred[indices]
        acc_list.append(accuracy_score(cw_true, cw_pred))
        mcc_list.append(matthews_corrcoef(cw_true, cw_pred))

    return {
        "Accuracy": (np.mean(acc_list), np.std(acc_list)),
        "MCC": (np.mean(mcc_list), np.std(mcc_list)),
    }


# ==============================================================================
# 3. LOOP DE TESTE PRINCIPAL
# ==============================================================================


def test_model(args):
    # Setup de pastas
    model_dir = os.path.dirname(args.model_path)
    test_results_dir = os.path.join(f"../{model_dir}", "tests_bootstrap")
    os.makedirs(test_results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executando teste em: {device}")

    # --- 1. Dados ---
    # Atenção: Certifique-se que estas transforms batem com o treinamento!
    data_transforms = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    print(f"Carregando dataset de: {args.test_dir}")
    test_dataset = datasets.ImageFolder(args.test_dir, transform=data_transforms)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )
    class_names = test_dataset.classes
    num_classes = len(class_names)
    print(f"Classes encontradas: {class_names}")

    # --- 2. Modelo ---
    model = MobileNetV2(num_classes=num_classes, width_mult=args.width_mult)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print("Pesos carregados com sucesso!")
    except Exception as e:
        print(f"\nERRO CRÍTICO ao carregar pesos: {e}")
        print("Verifique se a arquitetura do classificador é idêntica à do treino.")
        return

    model = model.to(device)
    model.eval()

    # --- 3. Inferência ---
    y_true = []
    y_pred = []
    inference_times = []

    print("Iniciando inferência...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)

            # Medição de tempo precisa
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.time()

            outputs = model(inputs)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.time()
            inference_times.append(
                (end - start) / inputs.size(0) * 1000
            )  # ms por imagem

            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # --- 4. Análises e Impressão no Terminal ---

    # A) Bootstrapping por Classe
    df_per_class = run_bootstrap_per_class(
        y_true, y_pred, class_names, n_iterations=1000
    )

    # B) Bootstrapping Global
    global_metrics = run_global_metrics_bootstrap(y_true, y_pred)

    # C) Matriz de Confusão Bruta (Pandas)
    cm = confusion_matrix(y_true, y_pred)
    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)

    # --- IMPRESSÃO NO TERMINAL (O que você pediu) ---
    print("\n" + "=" * 60)
    print("RESUMO DETALHADO DA AVALIAÇÃO")
    print("=" * 60)

    print("\n1. MÉTRICAS GLOBAIS (Média ± Desvio Padrão):")
    for k, v in global_metrics.items():
        print(f"   {k:<15}: {v[0]:.4f} ± {v[1]:.4f}")

    print(f"   Latência média : {np.mean(inference_times):.2f} ms/img")

    print("\n2. RESULTADOS POR CLASSE (Bootstrapping):")
    # Formata a tabela pandas para printar bonito no terminal
    print("-" * 60)
    print(df_per_class.to_string(index=False, justify="left"))
    print("-" * 60)

    print("\n3. MATRIZ DE CONFUSÃO (Real vs Predito):")
    print(df_cm)
    print("=" * 60 + "\n")

    # --- 5. Salvamento de Arquivos ---

    # Salvar Imagem da Matriz
    plot_confusion_matrix_heatmap(
        cm, class_names, os.path.join(test_results_dir, "confusion_matrix.png")
    )

    # Salvar CSVs
    df_per_class.to_csv(
        os.path.join(test_results_dir, "metrics_per_class.csv"), index=False
    )
    df_cm.to_csv(os.path.join(test_results_dir, "confusion_matrix_raw.csv"))

    # Salvar TXT
    with open(os.path.join(test_results_dir, "test_report.txt"), "w") as f:
        f.write("RELATÓRIO FINAL\n\n")
        f.write("Métricas Globais:\n")
        f.write(str(global_metrics) + "\n\n")
        f.write("Métricas por Classe:\n")
        f.write(df_per_class.to_string())
        f.write("\n\nMatriz de Confusão:\n")
        f.write(df_cm.to_string())

    print(f"Todos os resultados salvos em: {test_results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Teste MobileNetV2 com Métricas Detalhadas"
    )
    parser.add_argument(
        "--test_dir", type=str, required=True, help="Pasta com imagens de teste"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Arquivo .pth treinado"
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--width_mult", type=float, default=1.0)

    args = parser.parse_args()
    test_model(args)
