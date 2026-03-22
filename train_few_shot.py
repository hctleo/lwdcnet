import os
import time
import copy
import csv
import math
import argparse
import random
import numpy as np
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torch.utils.data import DataLoader, Subset

# ==============================================================================
# 1. IMPLEMENTAÇÃO DA MOBILENET V2 (CUSTOM COM SELETOR)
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
    def __init__(
        self, num_classes=1000, width_mult=1.0, init_weights=True, mode="baseline"
    ):
        super().__init__()

        # --- CONFIGURAÇÃO DA ARQUITETURA ---
        if mode == "baseline":
            # Configuração Original MobileNetV2
            inverted_residual_setting = [
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 160, 3, 2],
                [6, 320, 1, 1],
            ]
        else:  # proposed
            # Configuração Reduzida (Corte nas últimas camadas)
            inverted_residual_setting = [
                # [1, 16, 1, 1],
                # [6, 24, 2, 2],
                # [6, 32, 3, 2],
                # [6, 64, 4, 2],
                # [6, 96, 3, 1],
                # Camadas removidas para versão proposed
                # Proposed novo
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 128, 1, 1],
            ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = 512  # 1280 no original
        self.last_channel = last_channel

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

        # --- CONFIGURAÇÃO DO CLASSIFIER ---
        if mode == "baseline":
            self.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(last_channel, num_classes),
            )
        else:  # proposed
            # self.classifier = nn.Sequential(
            #     # Redução drástica de parâmetros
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

        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


# ==============================================================================
# 2. FUNÇÕES UTILITÁRIAS
# ==============================================================================


# Wrapper para aplicar transformações diferentes (Treino com Augmentation, Val sem)
class SubsetWrapper(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def setup_directories(base_name="run"):
    run_id = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    run_dir = os.path.join("runs_fewshot", f"{base_name}_{run_id}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


# Função para sortear índices balancedos por classe
def get_balanced_indices(dataset, n_train_per_class, n_val_per_class):
    # Organiza índices por classe
    indices_per_class = defaultdict(list)
    for idx, (_, class_id) in enumerate(dataset.samples):
        indices_per_class[class_id].append(idx)

    train_indices = []
    val_indices = []

    for class_id, indices in indices_per_class.items():
        # Mistura os índices dessa classe
        random.shuffle(indices)

        # Garante que temos imagens suficientes
        required = n_train_per_class + n_val_per_class
        if len(indices) < required:
            raise ValueError(
                f"Classe {class_id} tem apenas {len(indices)} imagens, mas precisa de {required}."
            )

        train_indices.extend(indices[:n_train_per_class])
        val_indices.extend(indices[n_train_per_class:required])

    return train_indices, val_indices


# ==============================================================================
# 3. LOOP DE TREINAMENTO FEW-SHOT REPETIDO
# ==============================================================================


def train_few_shot_repeated(args):
    main_run_dir = setup_directories(base_name=f"{args.mode}_fs_{args.n_train}shot")
    print(f"Iniciando Few-Shot Learning ({args.runs} runs).")
    print(f"Configuração: {args.n_train} treino / {args.n_val} validação por classe.")
    print(f"Modo: {args.mode}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Transformações
    transforms_dict = {
        "train": transforms.Compose(
            [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
        "val": transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
    }

    # Carrega dataset base (sem transforms ainda)
    full_dataset = datasets.ImageFolder(args.data_dir)
    num_classes = len(full_dataset.classes)

    run_accuracies = []

    # ================= LOOP DAS RUNS (REPETIÇÕES) =================
    for run_i in range(1, args.runs + 1):
        print(f"\n{'='*40}")
        print(f"RUN {run_i}/{args.runs}")
        print(f"{'='*40}")

        run_dir = os.path.join(main_run_dir, f"Run_{run_i:02d}")
        os.makedirs(run_dir, exist_ok=True)
        csv_path = os.path.join(run_dir, "metrics.csv")

        # 1. Sorteio dos dados para esta rodada
        train_idx, val_idx = get_balanced_indices(
            full_dataset, args.n_train, args.n_val
        )

        train_ds = SubsetWrapper(
            Subset(full_dataset, train_idx), transforms_dict["train"]
        )
        val_ds = SubsetWrapper(Subset(full_dataset, val_idx), transforms_dict["val"])

        dataloaders = {
            "train": DataLoader(
                train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4
            ),
            "val": DataLoader(
                val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4
            ),
        }
        dataset_sizes = {"train": len(train_ds), "val": len(val_ds)}
        print(
            f"Imagens sorteadas -> Treino: {dataset_sizes['train']} | Val: {dataset_sizes['val']}"
        )

        # 2. Inicializa Modelo do Zero para esta rodada
        model = MobileNetV2(
            num_classes=num_classes, mode=args.mode, init_weights=False
        ).to(device)

        # 3. Carrega Pesos (Checkpoint ou ImageNet)
        if args.checkpoint:
            print(f"[INFO] Carregando checkpoint base: {args.checkpoint}")
            checkpoint_state = torch.load(args.checkpoint, map_location=device)
            model_dict = model.state_dict()
            # Filtra apenas o que encaixa (Feature Extractor geralmente)
            pretrained_dict = {
                k: v
                for k, v in checkpoint_state.items()
                if k in model_dict and v.shape == model_dict[k].shape
            }
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
        else:
            print("[INFO] Usando pesos da ImageNet (features).")
            tv_model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
            tv_state = tv_model.state_dict()
            model_state = model.state_dict()
            pretrained_dict = {
                k: v
                for k, v in tv_state.items()
                if k in model_state and v.shape == model_state[k].shape
            }
            model_state.update(pretrained_dict)
            model.load_state_dict(model_state)

        # 4. Configuração de Treino
        criterion = nn.CrossEntropyLoss()

        # Congela features inicialmente
        for p in model.features.parameters():
            p.requires_grad = False

        optimizer = optim.Adam(model.classifier.parameters(), lr=args.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=5
        )

        # CSV - Correção do newline=""
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Epoch", "Train_Loss", "Train_Acc", "Val_Loss", "Val_Acc", "Time(s)"]
            )

        best_acc = 0.0
        best_model_wts = copy.deepcopy(model.state_dict())

        # ================= LOOP DE ÉPOCAS =================
        for epoch in range(args.epochs):
            epoch_start = time.time()

            # Fine-tuning: descongelar após X épocas
            if epoch == args.freeze_epochs:
                print(f"[Run {run_i}] Descongelando features para ajuste fino...")
                for p in model.features.parameters():
                    p.requires_grad = True
                optimizer = optim.Adam(model.parameters(), lr=1e-4)  # LR menor
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", factor=0.1, patience=5
                )

            epoch_metrics = {}

            for phase in ["train", "val"]:
                model.train() if phase == "train" else model.eval()

                running_loss = 0.0
                running_corrects = 0

                for inputs, labels in dataloaders[phase]:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == "train"):
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        _, preds = torch.max(outputs, 1)

                        if phase == "train":
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]

                epoch_metrics[f"{phase}_loss"] = epoch_loss
                epoch_metrics[f"{phase}_acc"] = epoch_acc.item()

                if phase == "val":
                    scheduler.step(epoch_loss)
                    if epoch_acc > best_acc:
                        best_acc = epoch_acc.item()
                        best_model_wts = copy.deepcopy(model.state_dict())

            epoch_time = time.time() - epoch_start

            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        epoch + 1,
                        f"{epoch_metrics['train_loss']:.4f}",
                        f"{epoch_metrics['train_acc']:.4f}",
                        f"{epoch_metrics['val_loss']:.4f}",
                        f"{epoch_metrics['val_acc']:.4f}",
                        f"{epoch_time:.2f}",
                    ]
                )

        print(f"Run {run_i} Finalizada. Melhor Val Acc: {best_acc:.4f}")
        torch.save(best_model_wts, os.path.join(run_dir, "best_model.pth"))
        run_accuracies.append(best_acc)

    # ================= RESUMO FINAL =================
    avg_acc = sum(run_accuracies) / len(run_accuracies)
    std_acc = np.std(run_accuracies)

    print("\n" + "=" * 40)
    print("RESULTADO GLOBAL (FEW-SHOT REPEATED)")
    print("=" * 40)
    print(f"Runs: {args.runs}")
    print(f"Shots: {args.n_train} train / {args.n_val} val")
    print(f"Acurácias: {[f'{x:.4f}' for x in run_accuracies]}")
    print(f"Média: {avg_acc:.4f} (+/- {std_acc:.4f})")

    with open(os.path.join(main_run_dir, "global_summary.txt"), "w") as f:
        f.write(f"Mode: {args.mode}\n")
        f.write(f"Runs: {args.runs}\n")
        f.write(f"Train/Val per Class: {args.n_train}/{args.n_val}\n")
        f.write(f"Acurácias: {run_accuracies}\n")
        f.write(f"Média: {avg_acc:.4f}\n")
        f.write(f"Desvio Padrão: {std_acc:.4f}\n")


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir", required=True, help="Pasta com as subpastas das classes"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Caminho do modelo pré-treinado (opcional)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="baseline",
        choices=["baseline", "proposed"],
        help="baseline ou proposed",
    )

    # Parâmetros do Few-Shot
    parser.add_argument(
        "--runs", type=int, default=10, help="Quantas vezes repetir o experimento"
    )
    parser.add_argument(
        "--n_train", type=int, default=50, help="Imagens de treino por classe"
    )
    parser.add_argument(
        "--n_val", type=int, default=10, help="Imagens de validação por classe"
    )

    # Parâmetros de Treino
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()

    if not os.path.exists(args.data_dir):
        print(f"Erro: {args.data_dir} não encontrado.")
    else:
        train_few_shot_repeated(args)
