import os
import argparse
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    precision_recall_fscore_support,
)
from sklearn.utils import resample
from sklearn.preprocessing import label_binarize

# ==============================================================================
# 1. REPETIÇÃO DA ARQUITETURA (Necessário para carregar os pesos)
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
        super().__init__()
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

        # baseline
        # self.classifier = nn.Sequential(
        #     nn.Dropout(0.2),
        #     nn.Linear(self.last_channel, num_classes),
        # )

        # proposed (exemplo)
        self.classifier = nn.Sequential(
            nn.Linear(self.last_channel, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ==============================================================================
# 2. FUNÇÕES DE VISUALIZAÇÃO, LOG E BOOTSTRAP
# ==============================================================================


def plot_training_history(csv_path, save_dir):
    """Gera os gráficos de Loss e Acurácia a partir do metrics.csv do treino."""
    if not csv_path:
        return
    if not os.path.exists(csv_path):
        print(f"Aviso: Arquivo de métricas de treino não encontrado em {csv_path}")
        return

    print("Gerando gráficos de histórico de treinamento...")
    df = pd.read_csv(csv_path)

    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(df["Epoch"], df["Train_Loss"], label="Train Loss")
    plt.plot(df["Epoch"], df["Val_Loss"], label="Val Loss")
    plt.title("Curva de Loss")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "training_loss_curve.png"))
    plt.close()

    # Plot Acurácia
    plt.figure(figsize=(10, 5))
    plt.plot(df["Epoch"], df["Train_Acc"], label="Train Acc")
    plt.plot(df["Epoch"], df["Val_Acc"], label="Val Acc")
    plt.title("Curva de Acurácia")
    plt.xlabel("Época")
    plt.ylabel("Acurácia")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "training_acc_curve.png"))
    plt.close()

    print("Gráficos de treino salvos.")


def plot_confusion_matrix_heatmap(cm, classes, save_path):
    """Plota e salva a matriz de confusão."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes
    )
    plt.title("Matriz de Confusão (Teste)")
    plt.ylabel("Verdadeiro")
    plt.xlabel("Predito")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def run_bootstrap_analysis(
    y_true, y_pred, y_probs, classes, n_iterations=1000, seed=42
):
    """
    Bootstrapping para calcular média e desvio padrão:
      - Métricas globais (Accuracy, Macro P/R/F1, MCC, AUC macro/weighted)
      - Métricas por classe (Precision/Recall/F1)
    """
    rng = np.random.default_rng(seed)
    print(f"\nIniciando Bootstrapping ({n_iterations} iterações)... aguarde.")

    # --- Globais ---
    stats_global = {
        "Accuracy": [],
        "Precision_Macro": [],
        "Recall_Macro": [],
        "F1_Macro": [],
        "MCC": [],
        "AUC_Macro": [],
        "AUC_Weighted": [],
    }

    # --- Por classe ---
    n_classes = len(classes)
    stats_per_class = {
        i: {"precision": [], "recall": [], "f1": []} for i in range(n_classes)
    }

    # arrays
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_probs = np.asarray(y_probs)

    # binarização para AUC (one-vs-rest)
    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))
    if n_classes == 2 and y_true_bin.shape[1] == 1:
        y_true_bin = np.hstack((1 - y_true_bin, y_true_bin))

    n = len(y_true)
    all_idx = np.arange(n)

    for _ in range(n_iterations):
        # reamostra com reposição (mesmo tamanho do conjunto original)
        # usando RNG do numpy para reprodutibilidade
        indices = rng.choice(all_idx, size=n, replace=True)

        cw_true = y_true[indices]
        cw_pred = y_pred[indices]
        cw_probs = y_probs[indices]
        cw_true_bin = y_true_bin[indices]

        # Globais
        stats_global["Accuracy"].append(accuracy_score(cw_true, cw_pred))
        stats_global["Precision_Macro"].append(
            precision_score(cw_true, cw_pred, average="macro", zero_division=0)
        )
        stats_global["Recall_Macro"].append(
            recall_score(cw_true, cw_pred, average="macro", zero_division=0)
        )
        stats_global["F1_Macro"].append(
            f1_score(cw_true, cw_pred, average="macro", zero_division=0)
        )
        stats_global["MCC"].append(matthews_corrcoef(cw_true, cw_pred))

        # AUC (pode falhar se uma classe faltar no bootstrap)
        try:
            stats_global["AUC_Macro"].append(
                roc_auc_score(cw_true_bin, cw_probs, average="macro", multi_class="ovr")
            )
            stats_global["AUC_Weighted"].append(
                roc_auc_score(
                    cw_true_bin, cw_probs, average="weighted", multi_class="ovr"
                )
            )
        except ValueError:
            pass

        # Por classe (vetorizado)
        p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(
            cw_true,
            cw_pred,
            average=None,
            labels=np.arange(n_classes),
            zero_division=0,
        )
        for cls_idx in range(n_classes):
            stats_per_class[cls_idx]["precision"].append(p_arr[cls_idx])
            stats_per_class[cls_idx]["recall"].append(r_arr[cls_idx])
            stats_per_class[cls_idx]["f1"].append(f_arr[cls_idx])

    # Consolida globais
    final_global = {}
    for k, vals in stats_global.items():
        if len(vals) > 0:
            final_global[k] = (float(np.mean(vals)), float(np.std(vals)))
        else:
            final_global[k] = None

    # Consolida por classe
    final_per_class = {}
    for cls_idx in range(n_classes):
        cls_name = classes[cls_idx]
        final_per_class[cls_name] = {}
        for metric_name, vals in stats_per_class[cls_idx].items():
            final_per_class[cls_name][metric_name] = (
                float(np.mean(vals)),
                float(np.std(vals)),
            )

    return final_global, final_per_class


# ==============================================================================
# 3. LOOP DE TESTE
# ==============================================================================


def test_model(args):
    # Diretório para salvar resultados do teste
    model_dir = os.path.dirname(args.model_path)
    test_results_dir = os.path.join(model_dir, "test_results_bootstrap_new_base")
    os.makedirs(test_results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executando teste em: {device}")

    # --- 1. Dados ---
    data_transforms = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    test_dataset = datasets.ImageFolder(args.test_dir, transform=data_transforms)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    class_names = test_dataset.classes
    num_classes = len(class_names)
    print(f"Classes encontradas: {class_names}")

    # --- 2. Carregar Modelo ---
    model = MobileNetV2(num_classes=num_classes, width_mult=args.width_mult)

    try:
        state = torch.load(args.model_path, map_location=device)
        model.load_state_dict(state)
        print("Pesos carregados com sucesso!")
    except Exception as e:
        print(f"Erro ao carregar pesos: {e}")
        return

    model = model.to(device)
    model.eval()

    # --- 3. Warm-up (aquecimento) ---
    print("Realizando warm-up...")
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    for _ in range(args.warmup_iters):
        with torch.no_grad():
            _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # --- 4. Inferência + tempo ---
    y_true = []
    y_pred = []
    y_probs = []
    inference_times_ms = []

    print("Iniciando inferência...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.time()

            outputs = model(inputs)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.time()

            # tempo médio por imagem (batch)
            batch_time = end_time - start_time
            avg_time_per_image_ms = (batch_time / inputs.size(0)) * 1000.0
            inference_times_ms.extend([avg_time_per_image_ms] * inputs.size(0))

            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            y_true.extend(labels.detach().cpu().numpy())
            y_pred.extend(preds.detach().cpu().numpy())
            y_probs.extend(probs.detach().cpu().numpy())

    # --- 5. Bootstrap (média ± std) ---
    global_results, per_class_results = run_bootstrap_analysis(
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        classes=class_names,
        n_iterations=args.bootstrap_iters,
        seed=args.seed,
    )

    # Tempo
    time_mean = (
        float(np.mean(inference_times_ms)) if len(inference_times_ms) else float("nan")
    )
    time_std = (
        float(np.std(inference_times_ms)) if len(inference_times_ms) else float("nan")
    )

    print(f"\n--- Estatísticas de Tempo de Inferência ---")
    print(f"Média por imagem: {time_mean:.4f} ms")
    print(f"Desvio Padrão:    {time_std:.4f} ms")
    print(f"Batch Size usado: {args.batch_size}")
    print("------------------------------------------")

    # --- 6. Matrizes/Reports (run único) ---
    acc = accuracy_score(y_true, y_pred)
    print(f"\nAcurácia no Teste (1 run): {acc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix_heatmap(
        cm, class_names, os.path.join(test_results_dir, "confusion_matrix.png")
    )

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\nRelatório de Classificação (1 run):")
    print(report)

    # --- 7. Salvar relatório TXT (com bootstrap) ---
    report_path = os.path.join(test_results_dir, "test_summary.txt")
    with open(report_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("RELATÓRIO DE PERFORMANCE DO MODELO\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Modelo: {args.model_path}\n")
        f.write(f"Device de Teste: {device}\n")
        f.write(f"Batch Size: {args.batch_size}\n\n")

        f.write(f"Métricas Globais (Bootstrapping {args.bootstrap_iters} iterações):\n")
        f.write("-" * 55 + "\n")

        def write_metric(key_name, display_name):
            val = global_results.get(key_name, None)
            if val is None:
                f.write(f"{display_name:<22}: N/A\n")
                return
            mean, std = val
            f.write(f"{display_name:<22}: {mean:.4f} ± {std:.4f}\n")

        write_metric("Accuracy", "Accuracy")
        write_metric("Precision_Macro", "Precision (Macro)")
        write_metric("Recall_Macro", "Recall (Macro)")
        write_metric("F1_Macro", "F1-score (Macro)")
        write_metric("MCC", "MCC")
        write_metric("AUC_Macro", "AUC (Macro)")
        write_metric("AUC_Weighted", "AUC (Weighted)")

        f.write("-" * 55 + "\n\n")

        # Tabela por classe
        f.write("--- Estatísticas por Classe (Média ± Std) ---\n")
        header = (
            f"{'Classe':<20} | {'Precision':<20} | {'Recall':<20} | {'F1-Score':<20}"
        )
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for cls in class_names:
            m = per_class_results[cls]
            p_mean, p_std = m["precision"]
            r_mean, r_std = m["recall"]
            f1_mean, f1_std = m["f1"]
            line = (
                f"{cls:<20} | "
                f"{p_mean:.4f} ± {p_std:.4f}   | "
                f"{r_mean:.4f} ± {r_std:.4f}   | "
                f"{f1_mean:.4f} ± {f1_std:.4f}"
            )
            f.write(line + "\n")

        f.write("-" * len(header) + "\n\n")

        f.write("Tempo de Inferência (Latency):\n")
        f.write(f"Média por amostra: {time_mean:.4f} ms\n")
        f.write(f"Desvio Padrão:     {time_std:.4f} ms\n\n")

        f.write("Relatório Sklearn (Sem desvio padrão — 1 run):\n")
        f.write(report)
        f.write("\n\nMatriz de Confusão:\n")
        f.write(str(cm))

    print(f"\nRelatório salvo em: {report_path}")

    print("\n--- RESUMO ESTATÍSTICO GLOBAL (BOOTSTRAP) ---")
    for k, v in global_results.items():
        if v is None:
            print(f"{k:<16}: N/A")
        else:
            print(f"{k:<16}: {v[0]:.4f} ± {v[1]:.4f}")
    print("--------------------------------------------")

    # --- 8. Salvar CSV com predições ---
    print("Salvando predições brutas...")
    cols = ["y_true", "y_pred"] + [f"prob_{c}" for c in class_names]
    y_true_arr = np.array(y_true).reshape(-1, 1)
    y_pred_arr = np.array(y_pred).reshape(-1, 1)
    y_probs_arr = np.array(y_probs)

    data_values = np.hstack((y_true_arr, y_pred_arr, y_probs_arr))
    df_preds = pd.DataFrame(data_values, columns=cols)
    df_preds.to_csv(os.path.join(test_results_dir, "test_predictions.csv"), index=False)

    # --- 9. Gráficos do Treinamento (Opcional) ---
    if args.train_metrics_csv:
        plot_training_history(args.train_metrics_csv, test_results_dir)

    print(f"\nTeste finalizado. Resultados salvos em: {test_results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Teste MobileNetV2 Custom com Bootstrap (média ± std)"
    )
    parser.add_argument(
        "--test_dir", type=str, required=True, help="Caminho da pasta de teste"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Caminho do arquivo .pth treinado"
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do batch")
    parser.add_argument(
        "--width_mult",
        type=float,
        default=1.0,
        help="Multiplicador de largura (deve ser o mesmo do treino)",
    )
    parser.add_argument(
        "--train_metrics_csv",
        type=str,
        default=None,
        help="(Opcional) Caminho do metrics.csv do treino para gerar gráficos",
    )

    # extras do bootstrap/execução
    parser.add_argument(
        "--bootstrap_iters", type=int, default=1000, help="Nº de iterações do bootstrap"
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed do bootstrap")
    parser.add_argument(
        "--warmup_iters", type=int, default=10, help="Nº de iterações de warm-up"
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="num_workers do DataLoader"
    )

    args = parser.parse_args()
    test_model(args)

# Exemplo:
# python3 test_bootstrap.py \
#   --test_dir "../datasets/RIAWELC_weld_cls_reduced/test" \
#   --model_path "./runs/2025-12-30_13-45-32/best_model.pth" \
#   --train_metrics_csv "./runs/2025-12-30_13-45-32/metrics.csv" \
#   --bootstrap_iters 1000
