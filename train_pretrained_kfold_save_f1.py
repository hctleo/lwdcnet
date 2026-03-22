import os
import argparse
import copy
import time
import math
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.model_selection import StratifiedKFold

# --- NOVA IMPORTAÇÃO ---
from sklearn.metrics import f1_score

# ==============================================================================
# 1. ARQUITETURA CUSTOMIZADA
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
        self, num_classes=1000, width_mult=1.0, mode="baseline", init_weights=True
    ):
        super().__init__()

        # --- CONFIGURAÇÃO DA ARQUITETURA ---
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
        else:  # proposed
            inverted_residual_setting = [
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                # [6, 128, 1, 1],
            ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = 1280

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

        # --- CLASSIFIER ---
        if mode == "baseline":
            self.classifier = nn.Sequential(
                nn.Dropout(0.2), nn.Linear(last_channel, num_classes)
            )
        else:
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
# 2. FUNÇÕES DE TREINAMENTO K-FOLD (COM F1-SCORE)
# ==============================================================================


def train_kfold(args):
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base_run_dir = f"runs_kfold/{args.mode}_{run_id}"
    os.makedirs(base_run_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Iniciando K-Fold Training ({args.folds} folds) no dispositivo: {device}")
    print(f"Modo: {args.mode.upper()} | Métrica de Validação: Macro F1-Score")

    # Transformações
    data_transforms = {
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

    full_dataset = datasets.ImageFolder(args.data_dir)
    classes = full_dataset.classes
    targets = full_dataset.targets
    print(f"Classes: {classes}")

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)

    for fold_idx, (train_idx, val_idx) in enumerate(
        skf.split(np.zeros(len(targets)), targets)
    ):
        print(f"\n{'='*40}")
        print(f"FOLD {fold_idx+1}/{args.folds}")
        print(f"{'='*40}")

        fold_dir = os.path.join(base_run_dir, f"fold_{fold_idx+1}")
        os.makedirs(fold_dir, exist_ok=True)

        train_subsampler = SubsetRandomSampler(train_idx)
        val_subsampler = SubsetRandomSampler(val_idx)

        train_dataset = datasets.ImageFolder(
            args.data_dir, transform=data_transforms["train"]
        )
        val_dataset = datasets.ImageFolder(
            args.data_dir, transform=data_transforms["val"]
        )

        dataloaders = {
            "train": DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                sampler=train_subsampler,
                num_workers=4,
            ),
            "val": DataLoader(
                val_dataset,
                batch_size=args.batch_size,
                sampler=val_subsampler,
                num_workers=4,
            ),
        }
        dataset_sizes = {"train": len(train_idx), "val": len(val_idx)}

        # Inicializa modelo
        model = MobileNetV2(
            num_classes=len(classes), mode=args.mode, init_weights=False
        ).to(device)

        # Carregar pesos ImageNet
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

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4)

        best_model_wts = copy.deepcopy(model.state_dict())

        # --- ALTERADO: Mudamos de best_acc para best_f1 ---
        best_f1 = 0.0

        for epoch in range(args.epochs):
            print(f"Epoch {epoch+1}/{args.epochs}", end=" ")

            for phase in ["train", "val"]:
                if phase == "train":
                    model.train()
                else:
                    model.eval()

                running_loss = 0.0

                # --- ALTERADO: Listas para guardar predições e labels da época ---
                epoch_preds = []
                epoch_labels = []

                for inputs, labels in dataloaders[phase]:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == "train"):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                        if phase == "train":
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)

                    # --- ALTERADO: Acumular resultados para calcular F1 ---
                    # Traz para CPU e converte para numpy
                    epoch_preds.extend(preds.cpu().numpy())
                    epoch_labels.extend(labels.cpu().numpy())

                epoch_loss = running_loss / dataset_sizes[phase]

                # --- ALTERADO: Calcular Acurácia e F1-Score ---
                # average='macro' calcula o F1 para cada classe e tira a média (bom para desbalanceados)
                epoch_f1 = f1_score(
                    epoch_labels, epoch_preds, average="macro", zero_division=0
                )

                # Cálculo simples de acurácia apenas para log (opcional)
                epoch_acc = np.mean(np.array(epoch_preds) == np.array(epoch_labels))

                if phase == "val":
                    print(
                        f"| Val Loss: {epoch_loss:.4f} | Val Acc: {epoch_acc:.4f} | Val F1: {epoch_f1:.4f}"
                    )
                else:
                    print(f"| Train Loss: {epoch_loss:.4f}", end="")

                # --- ALTERADO: Salvar melhor modelo baseado no F1 ---
                if phase == "val" and epoch_f1 > best_f1:
                    best_f1 = epoch_f1
                    best_model_wts = copy.deepcopy(model.state_dict())
                    # Opcional: Salvar checkpoint imediato se quiser
                    # torch.save(model.state_dict(), os.path.join(fold_dir, "best_model.pth"))

        print(f"\nFold {fold_idx+1} Finalizado. Melhor Val F1: {best_f1:.4f}")
        torch.save(best_model_wts, os.path.join(fold_dir, "best_model.pth"))

    print(f"\nTreinamento concluído. Salvo em: {base_run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Caminho para o dataset")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--mode", type=str, default="baseline", choices=["baseline", "proposed"]
    )

    args = parser.parse_args()

    if not os.path.exists(args.data_dir):
        print("Erro: data_dir não encontrado.")
    else:
        train_kfold(args)
