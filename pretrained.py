import os
import time
import copy
import csv
import math
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torch.utils.data import DataLoader


# ==============================================================================
# 1. IMPLEMENTAÇÃO DA MOBILENET V2 (CUSTOM)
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
    def __init__(self, num_classes=1000, width_mult=1.0, init_weights=True):
        super().__init__()

        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 128, 1, 1],
            # [6, 320, 1, 1],
        ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = 512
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

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(last_channel, num_classes),
        )

        # classifier do gemini
        # self.classifier = nn.Sequential(
        #     nn.Linear(last_channel, 256),
        #     nn.LayerNorm(256),
        #     nn.GELU(),
        #     nn.Dropout(0.3),
        #     nn.Linear(256, num_classes),
        # )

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


def count_total_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model):
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1024**2


def setup_directories():
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join("runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


# ==============================================================================
# 3. LOOP DE TREINAMENTO
# ==============================================================================


def train_model(args):
    run_dir = setup_directories()
    csv_path = os.path.join(run_dir, "metrics.csv")
    log_txt_path = os.path.join(run_dir, "training_summary.txt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    print(f"Carregando dados de: {args.train_dir} e {args.val_dir}")

    image_datasets = {
        "train": datasets.ImageFolder(args.train_dir, data_transforms["train"]),
        "val": datasets.ImageFolder(args.val_dir, data_transforms["val"]),
    }

    dataloaders = {
        "train": DataLoader(
            image_datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
        ),
        "val": DataLoader(
            image_datasets["val"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
        ),
    }

    dataset_sizes = {k: len(image_datasets[k]) for k in ["train", "val"]}
    class_names = image_datasets["train"].classes
    num_classes = len(class_names)

    model = MobileNetV2(num_classes=num_classes, init_weights=False).to(device)

    tv_model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    tv_state = tv_model.state_dict()
    model_state = model.state_dict()

    for k in tv_state:
        if k in model_state and model_state[k].shape == tv_state[k].shape:
            model_state[k] = tv_state[k]

    model.load_state_dict(model_state)

    for p in model.features.parameters():
        p.requires_grad = False

    num_params_total = count_total_parameters(model)
    num_params_trainable = count_trainable_parameters(model)
    model_size_mb = get_model_size_mb(model)

    print(f"Parâmetros totais     : {num_params_total:,}")
    print(f"Parâmetros treináveis : {num_params_trainable:,}")
    print(f"Tamanho do modelo     : {model_size_mb:.2f} MB")
    print(f"Salvando resultados em: {run_dir}")

    with open(log_txt_path, "w") as f:
        f.write(f"Run ID: {os.path.basename(run_dir)}\n")
        f.write(f"Data: {datetime.now()}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Classes: {class_names}\n")
        f.write(f"Parâmetros Totais: {num_params_total:,}\n")
        f.write(f"Parâmetros Treináveis (inicial): {num_params_trainable:,}\n")
        f.write(f"Tamanho do Modelo (MB): {model_size_mb:.2f}\n")
        f.write("-" * 40 + "\n")

    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["Epoch", "Train_Loss", "Train_Acc", "Val_Loss", "Val_Acc", "Time(s)"]
        )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=5
    )

    since = time.time()
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(args.epochs):
        epoch_start = time.time()

        if epoch == args.freeze_epochs:
            print("\n[INFO] Descongelando camadas para fine-tuning...")
            for p in model.features.parameters():
                p.requires_grad = True

            num_params_trainable_ft = count_trainable_parameters(model)
            print(
                f"[INFO] Parâmetros treináveis após fine-tuning: "
                f"{num_params_trainable_ft:,}"
            )

            with open(log_txt_path, "a") as f:
                f.write(
                    f"Parâmetros Treináveis após fine-tuning: "
                    f"{num_params_trainable_ft:,}\n"
                )

            optimizer = optim.Adam(model.parameters(), lr=1e-4)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.1, patience=5
            )

        print(f"\nEpoch {epoch + 1}/{args.epochs}")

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

            if phase == "train":
                print(f"train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
                epoch_metrics["train_loss"] = epoch_loss
                epoch_metrics["train_acc"] = epoch_acc.item()
            else:
                print(f"val   Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
                epoch_metrics["val_loss"] = epoch_loss
                epoch_metrics["val_acc"] = epoch_acc.item()
                scheduler.step(epoch_loss)

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    torch.save(
                        model.state_dict(),
                        os.path.join(run_dir, "best_model.pth"),
                    )

        epoch_time = time.time() - epoch_start

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    epoch + 1,
                    f"{epoch_metrics['train_loss']:.4f}",
                    f"{epoch_metrics['train_acc']:.4f}",
                    f"{epoch_metrics['val_loss']:.4f}",
                    f"{epoch_metrics['val_acc']:.4f}",
                    f"{epoch_time:.2f}",
                ]
            )

    total_time = time.time() - since
    print(f"\nTreinamento completo em {total_time // 60:.0f}m {total_time % 60:.0f}s")
    print(f"Melhor Acurácia Validação: {best_acc:.4f}")

    torch.save(model.state_dict(), os.path.join(run_dir, "last_model.pth"))

    with open(log_txt_path, "a") as f:
        f.write("\nTreinamento Finalizado.\n")
        f.write(f"Tempo Total: {total_time:.2f}s\n")
        f.write(f"Melhor Acurácia Validação: {best_acc:.4f}\n")


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--freeze_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()
    train_model(args)
