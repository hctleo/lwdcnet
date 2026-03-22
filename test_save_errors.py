import os
import argparse
import math
import time  # Importante para medição
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import torch.nn.functional as F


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
                # [6, 160, 2, 2],
                # [6, 320, 1, 1],
            ]
        else:
            self.inverted_residual_setting = inverted_residual_setting

        input_channel = _make_divisible(32 * width_mult, 8)
        self.last_channel = (
            _make_divisible(1280 * width_mult, 8) if width_mult > 1.0 else 1280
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

        # Classifier: LN + GELU + Dropout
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
# 2. FUNÇÕES DE VISUALIZAÇÃO E LOG
# ==============================================================================


def plot_training_history(csv_path, save_dir):
    """Gera os gráficos de Loss e Acurácia a partir do metrics.csv do treino."""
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


def safe_mkdir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def copy_error_images_by_true_class(
    dataset: datasets.ImageFolder,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: list,
    out_dir: str,
    max_per_class: int = 0,
):
    """
    Copia imagens erradas para uma estrutura:
      out_dir/errors_by_true/<classe_verdadeira>/<pred__classe_predita>/...

    Também salva um CSV resumo com as probs e caminhos originais.
    """
    errors_root = safe_mkdir(os.path.join(out_dir, "errors_by_true"))
    rows = []

    # dataset.samples: list[(path, class_index)]
    samples = dataset.samples
    assert len(samples) == len(
        y_true
    ), "Tamanho de samples != y_true; verifique o loader/ordem."

    # contador por (true_class, pred_class)
    pair_counter = {}

    for idx, (sample_path, true_idx_ds) in enumerate(samples):
        true_idx = int(y_true[idx])
        pred_idx = int(y_pred[idx])

        if true_idx == pred_idx:
            continue  # não é erro

        true_name = class_names[true_idx]
        pred_name = class_names[pred_idx]

        pair_key = (true_name, pred_name)
        pair_counter[pair_key] = pair_counter.get(pair_key, 0) + 1

        # limite opcional por par (true,pred) ou por classe verdadeira
        # Aqui aplico limite por par para não encher com um tipo de erro só.
        if max_per_class and pair_counter[pair_key] > max_per_class:
            continue

        # pasta: errors_by_true/<true>/<pred__predname>/
        subdir = safe_mkdir(os.path.join(errors_root, true_name, f"pred__{pred_name}"))

        src = sample_path
        src_name = os.path.basename(src)

        # renomeia para incluir info (idx, true, pred) e uma confiança (prob_pred)
        prob_pred = float(y_probs[idx][pred_idx])
        prob_true = float(y_probs[idx][true_idx])
        conf = f"pPred{prob_pred:.3f}_pTrue{prob_true:.3f}"

        dst_name = f"{idx:05d}__T_{true_name}__P_{pred_name}__{conf}__{src_name}"
        dst = os.path.join(subdir, dst_name)

        # copia
        try:
            shutil.copy2(src, dst)
        except Exception as e:
            print(f"[WARN] Falha ao copiar {src} -> {dst}: {e}")

        # salva linha com probs
        row = {
            "idx": idx,
            "src_path": src,
            "true_idx": true_idx,
            "pred_idx": pred_idx,
            "true_name": true_name,
            "pred_name": pred_name,
        }
        for ci, cname in enumerate(class_names):
            row[f"prob_{cname}"] = float(y_probs[idx][ci])
        rows.append(row)

    df_err = pd.DataFrame(rows)
    df_err.to_csv(os.path.join(out_dir, "errors_detailed.csv"), index=False)

    print(f"Erros copiados para: {errors_root}")
    print(f"CSV detalhado salvo em: {os.path.join(out_dir, 'errors_detailed.csv')}")
    print(f"Total de erros (após limite): {len(df_err)}")


# ==============================================================================
# 3. LOOP DE TESTE
# ==============================================================================


def test_model(args):
    # Diretório para salvar resultados do teste
    model_dir = os.path.dirname(args.model_path)
    test_results_dir = os.path.join(model_dir, "test_results_w_errors")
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
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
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

    # --- 3. Warm-up (Aquecimento da GPU) ---
    print("Realizando warm-up da GPU...")
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)

    # --- 4. Inferência e Medição de Tempo ---
    y_true = []
    y_pred = []
    y_probs = []

    inference_times_ms = []

    print("Iniciando inferência...")

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            # --- Bloco de Cronometragem ---
            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.time()

            outputs = model(inputs)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.time()
            # -----------------------------

            batch_time = end_time - start_time
            avg_time_per_image = batch_time / inputs.size(0)
            inference_times_ms.extend([avg_time_per_image * 1000] * inputs.size(0))

            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())

    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)
    y_probs = np.array(y_probs, dtype=float)

    # --- 5. Cálculo Estatístico do Tempo ---
    time_mean = float(np.mean(inference_times_ms))
    time_std = float(np.std(inference_times_ms))

    print(f"\n--- Estatísticas de Tempo de Inferência ---")
    print(f"Média por imagem: {time_mean:.4f} ms")
    print(f"Desvio Padrão:    {time_std:.4f} ms")
    print(f"Batch Size usado: {args.batch_size}")
    print(f"-------------------------------------------")

    # --- 6. Métricas e Relatórios ---
    acc = accuracy_score(y_true, y_pred)
    print(f"\nAcurácia no Teste: {acc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix_heatmap(
        cm, class_names, os.path.join(test_results_dir, "confusion_matrix.png")
    )

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\nRelatório de Classificação:")
    print(report)

    # Salvar relatório em TXT
    with open(os.path.join(test_results_dir, "test_summary.txt"), "w") as f:
        f.write(f"Modelo: {args.model_path}\n")
        f.write(f"Device de Teste: {device}\n")
        f.write(f"Acurácia: {acc:.4f}\n\n")

        f.write("--- Tempo de Inferência ---\n")
        f.write(f"Média por amostra: {time_mean:.4f} ms\n")
        f.write(f"Desvio Padrão: {time_std:.4f} ms\n")
        f.write(f"Batch Size: {args.batch_size}\n\n")

        f.write("Relatório Detalhado:\n")
        f.write(report)
        f.write("\n\nMatriz de Confusão:\n")
        f.write(str(cm))

    # Salvar CSV com predições detalhadas
    print("Salvando predições brutas...")
    cols = ["y_true", "y_pred"] + [f"prob_{c}" for c in class_names]
    data_rows = []
    for tr, pr, prob in zip(y_true, y_pred, y_probs):
        row = [int(tr), int(pr)] + [float(x) for x in prob]
        data_rows.append(row)

    df_preds = pd.DataFrame(data_rows, columns=cols)
    df_preds.to_csv(os.path.join(test_results_dir, "test_predictions.csv"), index=False)

    # --- 6.1 SALVAR ERROS POR CLASSE (NOVO) ---
    # Copia imagens erradas para pastas por classe verdadeira + classe predita
    # max_per_class=0 -> sem limite (copia tudo). Se quiser limitar, use ex.: 50.
    print("Salvando imagens dos erros por classe...")
    copy_error_images_by_true_class(
        dataset=test_dataset,
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        class_names=class_names,
        out_dir=test_results_dir,
        max_per_class=args.max_errors_per_pair,
    )

    # --- 7. Gráficos do Treinamento (Opcional) ---
    if args.train_metrics_csv:
        plot_training_history(args.train_metrics_csv, test_results_dir)

    print(f"\nTeste finalizado. Resultados salvos em: {test_results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Teste MobileNetV2 Custom")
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
    parser.add_argument(
        "--max_errors_per_pair",
        type=int,
        default=0,
        help="Limite de imagens copiadas por par (classe verdadeira, classe predita). 0 = sem limite.",
    )

    args = parser.parse_args()
    test_model(args)

# Exemplo:
# python3 test.py \
#   --test_dir "../datasets/RIAWELC_weld_cls_reduced/test" \
#   --model_path "./runs/2026-01-09_22-52-26/best_model.pth" \
#   --train_metrics_csv "./runs/2026-01-09_22-52-26/metrics.csv" \
#   --max_errors_per_pair 0
