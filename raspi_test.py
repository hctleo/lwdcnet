import os
import argparse
import csv
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import time
import psutil
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    confusion_matrix,
    roc_auc_score,
    classification_report,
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
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False),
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
        layers.extend([
            ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)

class MobileNetV2(nn.Module):
    def __init__(self, num_classes=1000, width_mult=1.0, mode="baseline"):
        super().__init__()
        if mode == "baseline":
            inverted_residual_setting = [
                [1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2],
                [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1],
            ]
        else:
            inverted_residual_setting = [
                [1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1],[6, 128, 1, 1],
            ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = 512
        features = [ConvBNReLU(3, input_channel, stride=2)]
        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, 8)
            for i in range(n):
                features.append(InvertedResidual(input_channel, output_channel, stride=s if i == 0 else 1, expand_ratio=t))
                input_channel = output_channel
        features.append(ConvBNReLU(input_channel, last_channel, kernel_size=1))
        self.features = nn.Sequential(*features)

        if mode == "baseline":
            self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(last_channel, num_classes))
        else:
            #self.classifier = nn.Sequential(
              #  nn.Linear(last_channel, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
             #   nn.Dropout(0.2), nn.Linear(64, num_classes),
            #)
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
# 2. FUNÇÕES AUXILIARES
# ==============================================================================

def plot_confusion_matrix(cm, classes, title, save_path):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def calculate_metrics(y_true, y_pred, y_probs, num_classes):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    try:
        y_true_bin = label_binarize(y_true, classes=range(num_classes))
        if num_classes == 2 and y_true_bin.shape[1] == 1:
            auc_macro = roc_auc_score(y_true, y_probs[:, 1])
            auc_weighted = auc_macro
        else:
            auc_macro = roc_auc_score(y_true_bin, y_probs, multi_class="ovr", average="macro")
            auc_weighted = roc_auc_score(y_true_bin, y_probs, multi_class="ovr", average="weighted")
    except Exception:
        auc_macro = 0.0
        auc_weighted = 0.0

    return {
        "Accuracy": acc, "Precision_Macro": precision, "Recall_Macro": recall,
        "F1_Macro": f1, "MCC": mcc, "AUC_Macro": auc_macro, "AUC_Weighted": auc_weighted,
    }

def save_detailed_csv(y_true, y_pred, y_probs, class_names, output_path):
    prob_cols = [f"prob_{c}" for c in class_names]
    df = pd.DataFrame(y_probs, columns=prob_cols)
    df.insert(0, "y_pred", y_pred)
    df.insert(0, "y_true", y_true)
    df.to_csv(output_path, index=False)

# ==============================================================================
# 3. LOOP DE AVALIAÇÃO K-FOLD (OTIMIZADO PARA RASPBERRY PI)
# ==============================================================================

def evaluate_kfold(args):
    # --- OTIMIZAÇÃO DE CPU PARA RASPBERRY PI ---
    torch.set_num_threads(4)  # Usa os 4 núcleos da RPi
    device = torch.device("cpu") # Força CPU
    
    print(f"Iniciando Testes K-Fold em: {device} (RPi Optimized)")

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    test_dataset = datasets.ImageFolder(args.test_dir, transform=test_transform)
    
    # --- OTIMIZAÇÃO CRÍTICA: num_workers=0 ---
    # Na RPi, num_workers > 0 causa gargalo no spawn de processos e trava o início.
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=0,  # <--- ZERO É MELHOR PARA RPI
        pin_memory=False
    )
    class_names = test_dataset.classes
    num_classes = len(class_names)

    print(f"Dataset: {len(test_dataset)} imgs | Classes: {num_classes}")

    experiment_dir = Path(args.experiment_dir)
    output_dir = experiment_dir / "test_results_kfold"
    output_dir.mkdir(exist_ok=True)

    fold_folders = sorted([d for d in experiment_dir.iterdir() if d.is_dir() and d.name.startswith("fold_")])
    if not fold_folders:
        print("Nenhuma pasta 'fold_XX' encontrada.")
        return

    all_metrics = []
    raw_predictions = []
    performance_stats = []
    per_class_list = []
    ensemble_probs_list = []
    y_true_global = []

    process = psutil.Process(os.getpid())

    for fold_folder in fold_folders:
        fold_id = fold_folder.name
        model_path = fold_folder / "best_model.pth"

        if not model_path.exists():
            continue

        print(f"\nAvaliando {fold_id}...")

        model = MobileNetV2(num_classes=num_classes, mode=args.mode).to(device)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        
        # Otimização de formato de memória para ARM (CPU)
        model = model.to(memory_format=torch.channels_last) 
        model.eval()

        y_true = []
        y_pred = []
        y_probs = []

        total_inference_time = 0.0
        total_images = 0
        peak_ram_sys_mb = 0.0

        with torch.no_grad():
            for inputs, labels in test_loader:
                # Move e converte formato
                inputs = inputs.to(device).to(memory_format=torch.channels_last)

                current_ram = process.memory_info().rss / (1024**2)
                if current_ram > peak_ram_sys_mb:
                    peak_ram_sys_mb = current_ram

                start_time = time.time()
                outputs = model(inputs)
                end_time = time.time()

                batch_time = end_time - start_time
                total_inference_time += batch_time
                total_images += inputs.size(0)

                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)

                y_true.extend(labels.numpy())
                y_pred.extend(preds.numpy())
                y_probs.extend(probs.numpy())

        avg_latency_ms = (total_inference_time / total_images) * 1000
        throughput_img_sec = total_images / total_inference_time
        
        print(f"  -> Latency: {avg_latency_ms:.4f} ms/img | Throughput: {throughput_img_sec:.2f} img/s")

        performance_stats.append({
            "Fold": fold_id,
            "Latency_ms": avg_latency_ms,
            "Throughput_img_s": throughput_img_sec,
            "Total_Time_s": total_inference_time,
            "Peak_System_RAM_MB": peak_ram_sys_mb,
            "Peak_VRAM_MB": 0.0 # RPi usa RAM compartilhada
        })

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_probs = np.array(y_probs)

        ensemble_probs_list.append(y_probs)
        if len(y_true_global) == 0:
            y_true_global = y_true

        metrics = calculate_metrics(y_true, y_pred, y_probs, num_classes)
        metrics["Fold"] = fold_id
        all_metrics.append(metrics)

        cls_report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
        for cls_name in class_names:
            if cls_name in cls_report:
                per_class_list.append({
                    "Fold": fold_id, "Class": cls_name,
                    "Precision": cls_report[cls_name]["precision"],
                    "Recall": cls_report[cls_name]["recall"],
                    "F1-Score": cls_report[cls_name]["f1-score"],
                    "Support": cls_report[cls_name]["support"],
                })

        save_detailed_csv(y_true, y_pred, y_probs, class_names, output_dir / f"predictions_{fold_id}.csv")

        # Salva Raw Predictions
        for idx, (true, pred) in enumerate(zip(y_true, y_pred)):
            img_name = os.path.basename(test_dataset.samples[idx][0])
            raw_predictions.append({
                "Fold": fold_id, "Image_Name": img_name,
                "True_Label": class_names[true], "Pred_Label": class_names[pred],
                "Correct": 1 if true == pred else 0,
            })

        cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
        plot_confusion_matrix(cm, class_names, f"Confusion Matrix - {fold_id}", output_dir / f"cm_{fold_id}.png")

    # ================= ENSEMBLE =================
    print("\nCalculando Ensemble...")
    if len(ensemble_probs_list) > 0:
        ensemble_probs_tensor = np.array(ensemble_probs_list)
        avg_probs = np.mean(ensemble_probs_tensor, axis=0)
        ensemble_preds = np.argmax(avg_probs, axis=1)

        ensemble_metrics = calculate_metrics(y_true_global, ensemble_preds, avg_probs, num_classes)
        ensemble_metrics["Fold"] = "Ensemble"
        all_metrics.append(ensemble_metrics)

        save_detailed_csv(y_true_global, ensemble_preds, avg_probs, class_names, output_dir / "predictions_Ensemble.csv")
        cm_ens = confusion_matrix(y_true_global, ensemble_preds, labels=range(num_classes))
        plot_confusion_matrix(cm_ens, class_names, "Confusion Matrix - Ensemble", output_dir / "cm_Ensemble.png")
        
        for idx, (true, pred) in enumerate(zip(y_true_global, ensemble_preds)):
            img_name = os.path.basename(test_dataset.samples[idx][0])
            raw_predictions.append({
                "Fold": "Ensemble", "Image_Name": img_name,
                "True_Label": class_names[true], "Pred_Label": class_names[pred],
                "Correct": 1 if true == pred else 0,
            })

    # ================= RELATÓRIOS FINAIS =================
    df_metrics = pd.DataFrame(all_metrics)
    cols = ["Fold"] + [c for c in df_metrics.columns if c != "Fold"]
    df_metrics = df_metrics[cols]
    df_metrics.to_csv(output_dir / "metrics_all_folds_ensemble.csv", index=False)

    df_folds_only = df_metrics[df_metrics["Fold"] != "Ensemble"].drop(columns=["Fold"])
    stats = df_folds_only.agg(["mean", "std"]).transpose()

    df_per_class = pd.DataFrame(per_class_list)
    per_class_stats = df_per_class.groupby("Class")[["Precision", "Recall", "F1-Score"]].agg(["mean", "std"])
    per_class_stats.to_csv(output_dir / "metrics_per_class_summary.csv")

    # Performance Report
    df_perf = pd.DataFrame(performance_stats)
    df_perf.to_csv(output_dir / "performance_metrics_folds.csv", index=False)
    perf_stats = df_perf.drop(columns=["Fold"]).agg(["mean", "std"]).transpose()
    
    total_time_mean = df_perf["Total_Time_s"].mean() if "Total_Time_s" in df_perf.columns else 0.0

    print("\n" + "=" * 60)
    print("RELATÓRIO K-FOLD FINAL")
    print("=" * 60)

    with open(output_dir / "performance_report.txt", "w") as f:
        f.write("RELATÓRIO DE PERFORMANCE (RPI OPTIMIZED)\n======================================\n\n")
        f.write(f"Device: {device}\n")
        f.write(f"Batch Size: {args.batch_size}\n")
        f.write(f"Avg Total Time per Fold: {total_time_mean:.2f} s\n\n")

        f.write("--- Médias por Fold ---\n")
        row_fmt = "{:<25} : {:<15} ± {:<15}\n"
        
        lat_mean = perf_stats.loc["Latency_ms", "mean"]
        lat_std = perf_stats.loc["Latency_ms", "std"]
        f.write(row_fmt.format("Latency (ms/img)", f"{lat_mean:.4f}", f"{lat_std:.4f}"))
        
        thr_mean = perf_stats.loc["Throughput_img_s", "mean"]
        thr_std = perf_stats.loc["Throughput_img_s", "std"]
        f.write(row_fmt.format("Throughput (img/s)", f"{thr_mean:.2f}", f"{thr_std:.2f}"))

        ram_mean = perf_stats.loc["Peak_System_RAM_MB", "mean"]
        ram_std = perf_stats.loc["Peak_System_RAM_MB", "std"]
        f.write(row_fmt.format("Peak System RAM (MB)", f"{ram_mean:.2f}", f"{ram_std:.2f}"))

        print("\n--- Performance ---")
        print(f"Latency    : {lat_mean:.4f} ± {lat_std:.4f} ms/img")
        print(f"Throughput : {thr_mean:.2f} ± {thr_std:.2f} img/s")

    # Relatório Métricas
    with open(output_dir / "final_report.txt", "w") as f:
        header = "RELATÓRIO K-FOLD (Acurácia/Métricas)\n====================================\n\n"
        f.write(header)
        f.write("--- Estatísticas Globais dos Folds (Estabilidade) ---\n")
        for metric in stats.index:
            line = f"{metric:15s}: {stats.loc[metric, 'mean']:.4f} ± {stats.loc[metric, 'std']:.4f}"
            f.write(line + "\n")

        f.write("\n--- Estatísticas por Classe (Média ± Std) ---\n")
        row_fmt = "{:<20} | {:<20} | {:<20} | {:<20}\n"
        header_tbl = row_fmt.format("Classe", "Precision", "Recall", "F1-Score")
        div_tbl = "-" * 86 + "\n"
        f.write(header_tbl)
        f.write(div_tbl)

        for cls_name in class_names:
            p_mean = per_class_stats.loc[cls_name, ("Precision", "mean")]
            p_std = per_class_stats.loc[cls_name, ("Precision", "std")]
            r_mean = per_class_stats.loc[cls_name, ("Recall", "mean")]
            r_std = per_class_stats.loc[cls_name, ("Recall", "std")]
            f1_mean = per_class_stats.loc[cls_name, ("F1-Score", "mean")]
            f1_std = per_class_stats.loc[cls_name, ("F1-Score", "std")]

            line = row_fmt.format(
                cls_name,
                f"{p_mean:.4f} ± {p_std:.4f}",
                f"{r_mean:.4f} ± {r_std:.4f}",
                f"{f1_mean:.4f} ± {f1_std:.4f}",
            )
            f.write(line)

        f.write("\n--- Resultado do Ensemble (Fusão) ---\n")
        if "Ensemble" in df_metrics["Fold"].values:
            ens_row = df_metrics[df_metrics["Fold"] == "Ensemble"].iloc[0]
            for metric in stats.index:
                line = f"{metric:15s}: {ens_row[metric]:.4f}"
                f.write(line + "\n")

    pd.DataFrame(raw_predictions).to_csv(output_dir / "raw_predictions.csv", index=False)

    print(f"\nResultados salvos em: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_dir", required=True)
    parser.add_argument("--test_dir", required=True)
    parser.add_argument("--mode", type=str, default="baseline")
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()

    if os.path.exists(args.experiment_dir) and os.path.exists(args.test_dir):
        evaluate_kfold(args)
    else:
        print("Diretórios não encontrados.")
