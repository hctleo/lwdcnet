# import os
# import argparse
# import math
# import time
# import torch
# import torch.nn as nn
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from torchvision import datasets, transforms
# from torch.utils.data import DataLoader
# from torch.nn import functional as F

# # NOVOS IMPORTS PARA MÉTRICAS
# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix,
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     matthews_corrcoef,
#     roc_auc_score,
# )
# from sklearn.utils import resample
# from sklearn.preprocessing import label_binarize

# # ==============================================================================
# # 1. ARQUITETURA MOBILENETV2
# # ==============================================================================


# def _make_divisible(v, divisor, min_value=None):
#     if min_value is None:
#         min_value = divisor
#     new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
#     if new_v < 0.9 * v:
#         new_v += divisor
#     return new_v


# class ConvBNReLU(nn.Sequential):
#     def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1):
#         padding = (kernel_size - 1) // 2
#         super(ConvBNReLU, self).__init__(
#             nn.Conv2d(
#                 in_planes,
#                 out_planes,
#                 kernel_size,
#                 stride,
#                 padding,
#                 groups=groups,
#                 bias=False,
#             ),
#             nn.BatchNorm2d(out_planes),
#             nn.ReLU6(inplace=True),
#         )


# class InvertedResidual(nn.Module):
#     def __init__(self, inp, oup, stride, expand_ratio):
#         super(InvertedResidual, self).__init__()
#         self.stride = stride
#         assert stride in [1, 2]
#         hidden_dim = int(round(inp * expand_ratio))
#         self.use_res_connect = self.stride == 1 and inp == oup
#         layers = []
#         if expand_ratio != 1:
#             layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))
#         layers.extend(
#             [
#                 ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
#                 nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
#                 nn.BatchNorm2d(oup),
#             ]
#         )
#         self.conv = nn.Sequential(*layers)

#     def forward(self, x):
#         return x + self.conv(x) if self.use_res_connect else self.conv(x)


# class MobileNetV2(nn.Module):
#     def __init__(
#         self, num_classes=1000, width_mult=1.0, inverted_residual_setting=None
#     ):
#         super(MobileNetV2, self).__init__()
#         if inverted_residual_setting is None:
#             self.inverted_residual_setting = [
#                 [1, 16, 1, 1],
#                 [6, 24, 2, 2],
#                 [6, 32, 3, 2],
#                 [6, 64, 4, 2],
#                 [6, 96, 3, 1],
#                 [6, 160, 3, 2],
#                 [6, 320, 1, 1],
#             ]
#         else:
#             self.inverted_residual_setting = inverted_residual_setting

#         input_channel = _make_divisible(32 * width_mult, 8)
#         self.last_channel = (
#             _make_divisible(1280 * width_mult, 8) if width_mult > 1.0 else 1280
#         )
#         features = [ConvBNReLU(3, input_channel, stride=2)]

#         for t, c, n, s in self.inverted_residual_setting:
#             output_channel = _make_divisible(c * width_mult, 8)
#             for i in range(n):
#                 stride = s if i == 0 else 1
#                 features.append(
#                     InvertedResidual(
#                         input_channel, output_channel, stride, expand_ratio=t
#                     )
#                 )
#                 input_channel = output_channel

#         features.append(ConvBNReLU(input_channel, self.last_channel, kernel_size=1))
#         self.features = nn.Sequential(*features)
#         # baseline
#         self.classifier = nn.Sequential(
#             nn.Dropout(0.2),
#             nn.Linear(self.last_channel, num_classes),
#         )

#         # proposto
#         # self.classifier = nn.Sequential(
#         #     nn.Linear(self.last_channel, 64),
#         #     nn.BatchNorm1d(64),
#         #     nn.ReLU(inplace=True),
#         #     nn.Dropout(0.2),
#         #     nn.Linear(64, num_classes),
#         # )

#         # Novo proposto
#         # self.classifier = nn.Sequential(
#         #     nn.Linear(self.last_channel, 256),
#         #     nn.LayerNorm(256),
#         #     nn.GELU(),
#         #     nn.Dropout(0.3),
#         #     nn.Linear(256, num_classes),
#         # )

#     def forward(self, x):
#         x = self.features(x)
#         x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
#         x = torch.flatten(x, 1)
#         x = self.classifier(x)
#         return x


# # ==============================================================================
# # 2. FUNÇÕES AUXILIARES E BOOTSTRAPPING
# # ==============================================================================


# def plot_confusion_matrix_heatmap(cm, classes, save_path):
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(
#         cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes
#     )
#     plt.title("Matriz de Confusão (Teste)")
#     plt.ylabel("Verdadeiro")
#     plt.xlabel("Predito")
#     plt.tight_layout()
#     plt.savefig(save_path)
#     plt.close()


# def run_bootstrap_analysis(y_true, y_pred, y_probs, classes, n_iterations=1000):
#     """
#     Realiza Bootstrapping para calcular média e desvio padrão das métricas.
#     """
#     print(f"\nIniciando Bootstrapping ({n_iterations} iterações)... aguarde.")

#     # Prepara listas para armazenar métricas de cada iteração
#     stats = {
#         "Accuracy": [],
#         "Precision_Macro": [],
#         "Recall_Macro": [],
#         "F1_Macro": [],
#         "MCC": [],
#         "AUC_Macro": [],
#         "AUC_Weighted": [],
#     }

#     # Prepara dados para AUC (Binarização one-vs-rest)
#     n_classes = len(classes)
#     y_true_bin = label_binarize(y_true, classes=range(n_classes))
#     # Se for binário, o label_binarize retorna apenas uma coluna, precisamos ajustar se necessário
#     if n_classes == 2 and y_true_bin.shape[1] == 1:
#         y_true_bin = np.hstack((1 - y_true_bin, y_true_bin))

#     # Converte para numpy arrays para facilitar indexação
#     y_true = np.array(y_true)
#     y_pred = np.array(y_pred)
#     y_probs = np.array(y_probs)

#     # Loop de Bootstrapping
#     for i in range(n_iterations):
#         # Reamostragem com reposição (mantém o mesmo tamanho do dataset original)
#         indices = resample(np.arange(len(y_true)), replace=True)

#         # Seleciona as amostras baseadas nos índices sorteados
#         cw_true = y_true[indices]
#         cw_pred = y_pred[indices]
#         cw_probs = y_probs[indices]
#         cw_true_bin = y_true_bin[indices]  # Para AUC

#         # Verifica se todas as classes estão presentes na amostra (para evitar erros de cálculo)
#         # Se alguma classe faltar, métricas macro podem dar warning, mas sklearn lida com isso.

#         # 1. Accuracy
#         stats["Accuracy"].append(accuracy_score(cw_true, cw_pred))

#         # 2. Precision, Recall, F1 (Macro)
#         stats["Precision_Macro"].append(
#             precision_score(cw_true, cw_pred, average="macro", zero_division=0)
#         )
#         stats["Recall_Macro"].append(
#             recall_score(cw_true, cw_pred, average="macro", zero_division=0)
#         )
#         stats["F1_Macro"].append(
#             f1_score(cw_true, cw_pred, average="macro", zero_division=0)
#         )

#         # 3. MCC
#         stats["MCC"].append(matthews_corrcoef(cw_true, cw_pred))

#         # 4. AUC (Macro e Weighted)
#         try:
#             # multi_class='ovr' é padrão para One-vs-Rest, lida com binário e multiclasse
#             stats["AUC_Macro"].append(
#                 roc_auc_score(cw_true_bin, cw_probs, average="macro", multi_class="ovr")
#             )
#             stats["AUC_Weighted"].append(
#                 roc_auc_score(
#                     cw_true_bin, cw_probs, average="weighted", multi_class="ovr"
#                 )
#             )
#         except ValueError:
#             # Caso raro onde uma classe não aparece na amostra bootstrap
#             pass

#     # Calcula Média e Desvio Padrão
#     final_results = {}
#     for key, values in stats.items():
#         if len(values) > 0:
#             mean = np.mean(values)
#             std = np.std(values)
#             final_results[key] = (mean, std)

#     return final_results


# # ==============================================================================
# # 3. LOOP DE TESTE PRINCIPAL
# # ==============================================================================


# def test_model(args):
#     model_dir = os.path.dirname(args.model_path)
#     test_results_dir = os.path.join(model_dir, "test_results_bootsrap")
#     os.makedirs(test_results_dir, exist_ok=True)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Executando teste em: {device}")

#     # --- 1. Dados ---
#     data_transforms = transforms.Compose(
#         [
#             transforms.Resize(256),
#             transforms.CenterCrop(224),
#             transforms.ToTensor(),
#             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
#         ]
#     )

#     test_dataset = datasets.ImageFolder(args.test_dir, transform=data_transforms)
#     test_loader = DataLoader(
#         test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
#     )
#     class_names = test_dataset.classes
#     num_classes = len(class_names)

#     # --- 2. Modelo ---
#     model = MobileNetV2(num_classes=num_classes, width_mult=args.width_mult)
#     try:
#         model.load_state_dict(torch.load(args.model_path, map_location=device))
#         print("Pesos carregados com sucesso!")
#     except Exception as e:
#         print(f"Erro ao carregar pesos: {e}")
#         return

#     model = model.to(device)
#     model.eval()

#     # --- 3. Warm-up ---
#     dummy_input = torch.randn(1, 3, 224, 224).to(device)
#     for _ in range(5):
#         _ = model(dummy_input)

#     # --- 4. Inferência ---
#     y_true = []
#     y_pred = []
#     y_probs = []
#     inference_times_ms = []

#     print("Iniciando inferência...")
#     with torch.no_grad():
#         for inputs, labels in test_loader:
#             inputs = inputs.to(device)

#             if device.type == "cuda":
#                 torch.cuda.synchronize()
#             start_time = time.time()

#             outputs = model(inputs)

#             if device.type == "cuda":
#                 torch.cuda.synchronize()
#             end_time = time.time()

#             # Tempo
#             inference_times_ms.extend(
#                 [((end_time - start_time) / inputs.size(0)) * 1000] * inputs.size(0)
#             )

#             # Métricas
#             probs = F.softmax(outputs, dim=1)
#             _, preds = torch.max(outputs, 1)

#             y_true.extend(labels.cpu().numpy())
#             y_pred.extend(preds.cpu().numpy())
#             y_probs.extend(probs.cpu().numpy())

#     # --- 5. Análise Estatística (BOOTSTRAP) ---
#     bootstrap_results = run_bootstrap_analysis(
#         y_true, y_pred, y_probs, class_names, n_iterations=1000
#     )

#     # Estatísticas de Tempo
#     time_mean = np.mean(inference_times_ms)
#     time_std = np.std(inference_times_ms)

#     # Matriz de Confusão e Report Básico
#     cm = confusion_matrix(y_true, y_pred)
#     plot_confusion_matrix_heatmap(
#         cm, class_names, os.path.join(test_results_dir, "confusion_matrix.png")
#     )
#     report_sklearn = classification_report(
#         y_true, y_pred, target_names=class_names, digits=4
#     )

#     # --- 6. Geração do Relatório Final (TXT) ---
#     report_path = os.path.join(test_results_dir, "test_summary.txt")

#     with open(report_path, "w") as f:
#         # Cabeçalho
#         f.write("=" * 50 + "\n")
#         f.write("RELATÓRIO DE PERFORMANCE DO MODELO\n")
#         f.write("=" * 50 + "\n\n")

#         # Bloco de Métricas Estatísticas (O que você pediu)
#         f.write("Métricas Globais (Bootstrapping 1000 iterações):\n")
#         f.write("-" * 40 + "\n")

#         # Função auxiliar para formatar linha
#         def write_metric(key_name, display_name):
#             if key_name in bootstrap_results:
#                 mean, std = bootstrap_results[key_name]
#                 f.write(f"{display_name:<15}: {mean:.4f} ± {std:.4f}\n")
#             else:
#                 f.write(f"{display_name:<15}: N/A\n")

#         write_metric("Accuracy", "Accuracy")
#         write_metric("Precision_Macro", "Precision_Macro")
#         write_metric("Recall_Macro", "Recall_Macro")
#         write_metric("F1_Macro", "F1_Macro")
#         write_metric("MCC", "MCC")
#         write_metric("AUC_Macro", "AUC_Macro")
#         write_metric("AUC_Weighted", "AUC_Weighted")

#         f.write("-" * 40 + "\n\n")

#         # Tempo de Inferência
#         f.write("Tempo de Inferência (Latency):\n")
#         f.write(f"Média por img  : {time_mean:.4f} ms\n")
#         f.write(f"Desvio Padrão  : {time_std:.4f} ms\n")
#         f.write(f"Batch Size     : {args.batch_size}\n\n")

#         # Detalhes Clássicos
#         f.write("Relatório por Classe (Sklearn):\n")
#         f.write(report_sklearn)
#         f.write("\nMatriz de Confusão:\n")
#         f.write(str(cm))

#     print(f"\nRelatório salvo em: {report_path}")

#     # Print no terminal do bloco principal para conferência rápida
#     print("\n--- RESUMO ESTATÍSTICO ---")
#     for k, v in bootstrap_results.items():
#         print(f"{k:<15}: {v[0]:.4f} ± {v[1]:.4f}")
#     print("--------------------------")

#     # Salvar CSV (Opcional, mantém o código antigo)
#     cols = ["y_true", "y_pred"] + [f"prob_{c}" for c in class_names]
#     # Concatena arrays para criar o dataframe corretamente
#     y_true_arr = np.array(y_true).reshape(-1, 1)
#     y_pred_arr = np.array(y_pred).reshape(-1, 1)
#     y_probs_arr = np.array(y_probs)

#     data_values = np.hstack((y_true_arr, y_pred_arr, y_probs_arr))
#     df_preds = pd.DataFrame(data_values, columns=cols)
#     df_preds.to_csv(os.path.join(test_results_dir, "test_predictions.csv"), index=False)


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(
#         description="Teste MobileNetV2 Custom com Métricas Estatísticas"
#     )
#     parser.add_argument(
#         "--test_dir", type=str, required=True, help="Caminho da pasta de teste"
#     )
#     parser.add_argument(
#         "--model_path", type=str, required=True, help="Caminho do arquivo .pth"
#     )
#     parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do batch")
#     parser.add_argument(
#         "--width_mult", type=float, default=1.0, help="Multiplicador de largura"
#     )
#     parser.add_argument(
#         "--train_metrics_csv", type=str, default=None, help="Opcional: CSV de treino"
#     )

#     args = parser.parse_args()
#     test_model(args)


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
from torch.nn import functional as F

# NOVOS IMPORTS PARA MÉTRICAS
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    precision_recall_fscore_support,  # <--- ADICIONADO PARA EFICIÊNCIA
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
                # [1, 16, 1, 1],
                # [6, 24, 2, 2],
                # [6, 32, 3, 2],
                # [6, 64, 4, 2],
                # [6, 96, 3, 1],
                # [6, 128, 1, 1],
                # # [6, 320, 1, 1],
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 160, 3, 2],
                [6, 320, 1, 1],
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

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.last_channel, num_classes),
        )

        # proposed
        # self.classifier = nn.Sequential(
        #     nn.Linear(self.last_channel, 256),
        #     nn.LayerNorm(256),
        #     nn.GELU(),
        #     nn.Dropout(0.3),
        #     nn.Linear(256, num_classes),
        # )

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ==============================================================================
# 2. FUNÇÕES AUXILIARES E BOOTSTRAPPING (MODIFICADO)
# ==============================================================================


def plot_confusion_matrix_heatmap(cm, classes, save_path):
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


def run_bootstrap_analysis(y_true, y_pred, y_probs, classes, n_iterations=1000):
    """
    Realiza Bootstrapping para métricas globais E por classe.
    """
    print(f"\nIniciando Bootstrapping ({n_iterations} iterações)... aguarde.")

    # --- Estruturas para Métricas Globais ---
    stats_global = {
        "Accuracy": [],
        "Precision_Macro": [],
        "Recall_Macro": [],
        "F1_Macro": [],
        "MCC": [],
        "AUC_Macro": [],
        "AUC_Weighted": [],
    }

    # --- Estruturas para Métricas Por Classe ---
    # Dicionário onde a chave é o índice da classe (0, 1, 2...)
    # e o valor é outro dict com listas para P, R, F1.
    n_classes = len(classes)
    stats_per_class = {
        i: {"precision": [], "recall": [], "f1": []} for i in range(n_classes)
    }

    # Prepara dados para AUC
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    if n_classes == 2 and y_true_bin.shape[1] == 1:
        y_true_bin = np.hstack((1 - y_true_bin, y_true_bin))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    for i in range(n_iterations):
        # Reamostragem
        indices = resample(np.arange(len(y_true)), replace=True)
        cw_true = y_true[indices]
        cw_pred = y_pred[indices]
        cw_probs = y_probs[indices]
        cw_true_bin = y_true_bin[indices]

        # 1. Métricas Globais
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

        # 2. Métricas Por Classe (Usando precision_recall_fscore_support para velocidade)
        # average=None retorna arrays com valores para cada classe
        p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(
            cw_true, cw_pred, average=None, labels=range(n_classes), zero_division=0
        )

        for cls_idx in range(n_classes):
            stats_per_class[cls_idx]["precision"].append(p_arr[cls_idx])
            stats_per_class[cls_idx]["recall"].append(r_arr[cls_idx])
            stats_per_class[cls_idx]["f1"].append(f_arr[cls_idx])

    # --- Processa Resultados Globais ---
    final_global = {}
    for key, values in stats_global.items():
        if len(values) > 0:
            final_global[key] = (np.mean(values), np.std(values))

    # --- Processa Resultados Por Classe ---
    final_per_class = {}
    for cls_idx, metrics in stats_per_class.items():
        cls_name = classes[cls_idx]
        final_per_class[cls_name] = {}
        for metric_name, values in metrics.items():
            final_per_class[cls_name][metric_name] = (np.mean(values), np.std(values))

    return final_global, final_per_class


# ==============================================================================
# 3. LOOP DE TESTE PRINCIPAL
# ==============================================================================


def test_model(args):
    model_dir = os.path.dirname(args.model_path)
    test_results_dir = os.path.join(f"../{model_dir}", "test_results_bootsrap")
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

    # --- 2. Modelo ---
    model = MobileNetV2(num_classes=num_classes, width_mult=args.width_mult)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print("Pesos carregados com sucesso!")
    except Exception as e:
        print(f"Erro ao carregar pesos: {e}")
        return

    model = model.to(device)
    model.eval()

    # --- 3. Inferência ---
    y_true = []
    y_pred = []
    y_probs = []
    inference_times_ms = []

    print("Iniciando inferência...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.time()

            outputs = model(inputs)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.time()

            inference_times_ms.extend(
                [((end_time - start_time) / inputs.size(0)) * 1000] * inputs.size(0)
            )

            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())

    # --- 4. Análise Estatística (BOOTSTRAP) ---
    # Agora retorna duas variáveis
    global_results, per_class_results = run_bootstrap_analysis(
        y_true, y_pred, y_probs, class_names, n_iterations=1000
    )

    time_mean = np.mean(inference_times_ms)
    time_std = np.std(inference_times_ms)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix_heatmap(
        cm, class_names, os.path.join(test_results_dir, "confusion_matrix.png")
    )
    report_sklearn = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )

    # --- 5. Geração do Relatório Final (TXT) ---
    report_path = os.path.join(test_results_dir, "test_summary.txt")

    with open(report_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("RELATÓRIO DE PERFORMANCE DO MODELO\n")
        f.write("=" * 80 + "\n\n")

        # 5.1 Métricas Globais
        f.write("Métricas Globais (Bootstrapping 1000 iterações):\n")
        f.write("-" * 50 + "\n")

        def write_metric(key_name, display_name):
            if key_name in global_results:
                mean, std = global_results[key_name]
                f.write(f"{display_name:<20}: {mean:.4f} ± {std:.4f}\n")
            else:
                f.write(f"{display_name:<20}: N/A\n")

        write_metric("Accuracy", "Accuracy")
        write_metric("Precision_Macro", "Precision_Macro")
        write_metric("Recall_Macro", "Recall_Macro")
        write_metric("F1_Macro", "F1_Macro")
        write_metric("MCC", "MCC")
        write_metric("AUC_Macro", "AUC_Macro")
        write_metric("AUC_Weighted", "AUC_Weighted")
        f.write("\n")

        # 5.2 Estatísticas por Classe (TABELA SOLICITADA)
        f.write("--- Estatísticas por Classe (Média ± Std) ---\n")

        # Cabeçalho da tabela
        # Ajuste os valores {:<20} se suas classes tiverem nomes muito longos
        header = (
            f"{'Classe':<20} | {'Precision':<20} | {'Recall':<20} | {'F1-Score':<20}"
        )
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for cls in class_names:
            metrics = per_class_results[cls]
            p_mean, p_std = metrics["precision"]
            r_mean, r_std = metrics["recall"]
            f1_mean, f1_std = metrics["f1"]

            # Formatação da linha
            line = (
                f"{cls:<20} | "
                f"{p_mean:.4f} ± {p_std:.4f}   | "
                f"{r_mean:.4f} ± {r_std:.4f}   | "
                f"{f1_mean:.4f} ± {f1_std:.4f}"
            )
            f.write(line + "\n")

        f.write("-" * len(header) + "\n\n")

        # 5.3 Tempo e Extras
        f.write("Tempo de Inferência (Latency):\n")
        f.write(f"Média por img      : {time_mean:.4f} ms\n")
        f.write(f"Desvio Padrão      : {time_std:.4f} ms\n\n")

        f.write("Relatório Sklearn (Sem Desvio Padrão - Apenas 1 run):\n")
        f.write(report_sklearn)
        f.write("\nMatriz de Confusão:\n")
        f.write(str(cm))

    print(f"\nRelatório salvo em: {report_path}")
    print("\n--- RESUMO ESTATÍSTICO GLOBAL ---")
    for k, v in global_results.items():
        print(f"{k:<15}: {v[0]:.4f} ± {v[1]:.4f}")
    print("---------------------------------")

    # Salvar CSV
    cols = ["y_true", "y_pred"] + [f"prob_{c}" for c in class_names]
    y_true_arr = np.array(y_true).reshape(-1, 1)
    y_pred_arr = np.array(y_pred).reshape(-1, 1)
    y_probs_arr = np.array(y_probs)
    data_values = np.hstack((y_true_arr, y_pred_arr, y_probs_arr))
    df_preds = pd.DataFrame(data_values, columns=cols)
    df_preds.to_csv(os.path.join(test_results_dir, "test_predictions.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Teste MobileNetV2 Custom com Métricas Estatísticas"
    )
    parser.add_argument(
        "--test_dir", type=str, required=True, help="Caminho da pasta de teste"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Caminho do arquivo .pth"
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do batch")
    parser.add_argument(
        "--width_mult", type=float, default=1.0, help="Multiplicador de largura"
    )
    parser.add_argument(
        "--train_metrics_csv", type=str, default=None, help="Opcional: CSV de treino"
    )
    args = parser.parse_args()
    test_model(args)
