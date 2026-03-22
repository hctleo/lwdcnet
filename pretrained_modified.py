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
            # [6, 160, 1, 2],
            # [6, 320, 1, 1],
        ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = 1280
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

        # Classifier (head) robusto: LayerNorm + GELU (independe do batch) + Dropout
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


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        bs = inputs.size(0)
        running_loss += loss.item() * bs
        running_corrects += (preds == labels).sum().item()
        total += bs

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc


# ==============================================================================
# 3. LOOP DE TREINAMENTO
# ==============================================================================


def train_model(args):
    run_dir = setup_directories()
    csv_path = os.path.join(run_dir, "metrics.csv")
    log_txt_path = os.path.join(run_dir, "training_summary.txt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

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

    # Para comparar "train vs val" de forma justa: train_eval sem augment (usa transforms de val)
    train_eval_dataset = datasets.ImageFolder(args.train_dir, data_transforms["val"])

    dataloaders = {
        "train": DataLoader(
            image_datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            image_datasets["val"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=pin_memory,
        ),
        "train_eval": DataLoader(
            train_eval_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=pin_memory,
        ),
    }

    dataset_sizes = {k: len(image_datasets[k]) for k in ["train", "val"]}
    class_names = image_datasets["train"].classes
    num_classes = len(class_names)

    model = MobileNetV2(num_classes=num_classes, init_weights=False).to(device)

    # Carrega pesos do torchvision onde bater shape
    tv_model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    tv_state = tv_model.state_dict()
    model_state = model.state_dict()

    for k in tv_state:
        if k in model_state and model_state[k].shape == tv_state[k].shape:
            model_state[k] = tv_state[k]

    model.load_state_dict(model_state)

    # Congela features inicialmente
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
        f.write(f"Label smoothing: {args.label_smoothing}\n")
        f.write(f"Weight decay: {args.weight_decay}\n")
        f.write("-" * 40 + "\n")

    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(
            [
                "Epoch",
                "Train_Loss",
                "Train_Acc",
                "TrainEval_Loss",
                "TrainEval_Acc",
                "Val_Loss",
                "Val_Acc",
                "LR_Backbone",
                "LR_Head",
                "Time(s)",
            ]
        )

    # Sugestões aplicadas:
    # - Label smoothing (melhor calibração/robustez)
    # - AdamW + weight_decay
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # Treina só a cabeça inicialmente
    optimizer = optim.AdamW(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=5
    )

    since = time.time()
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(args.epochs):
        epoch_start = time.time()

        # Fine-tuning: descongela features e usa LR discriminativo
        if epoch == args.freeze_epochs:
            print("\n[INFO] Descongelando camadas para fine-tuning...")
            for p in model.features.parameters():
                p.requires_grad = True

            num_params_trainable_ft = count_trainable_parameters(model)
            print(
                f"[INFO] Parâmetros treináveis após fine-tuning: {num_params_trainable_ft:,}"
            )

            with open(log_txt_path, "a") as f:
                f.write(
                    f"Parâmetros Treináveis após fine-tuning: {num_params_trainable_ft:,}\n"
                )
                f.write(f"FT LR backbone: {args.ft_lr_backbone}\n")
                f.write(f"FT LR head: {args.ft_lr_head}\n")

            optimizer = optim.AdamW(
                [
                    {"params": model.features.parameters(), "lr": args.ft_lr_backbone},
                    {"params": model.classifier.parameters(), "lr": args.ft_lr_head},
                ],
                weight_decay=args.weight_decay,
            )

            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.1, patience=5
            )

        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        # -------------------------
        # TRAIN
        # -------------------------
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders["train"]:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            loss.backward()
            optimizer.step()

            bs = inputs.size(0)
            running_loss += loss.item() * bs
            running_corrects += (preds == labels).sum().item()

        train_loss = running_loss / dataset_sizes["train"]
        train_acc = running_corrects / dataset_sizes["train"]
        print(f"train Loss: {train_loss:.4f} Acc: {train_acc:.4f}")

        # -------------------------
        # TRAIN_EVAL (sem augment, model.eval())
        # -------------------------
        train_eval_loss, train_eval_acc = evaluate(
            model, dataloaders["train_eval"], criterion, device
        )
        print(f"train(eval) Loss: {train_eval_loss:.4f} Acc: {train_eval_acc:.4f}")

        # -------------------------
        # VAL
        # -------------------------
        val_loss, val_acc = evaluate(model, dataloaders["val"], criterion, device)
        print(f"val   Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        scheduler.step(val_loss)

        # LRs atuais (para log)
        lr_backbone = None
        lr_head = None
        if len(optimizer.param_groups) == 1:
            lr_head = optimizer.param_groups[0]["lr"]
        elif len(optimizer.param_groups) >= 2:
            lr_backbone = optimizer.param_groups[0]["lr"]
            lr_head = optimizer.param_groups[1]["lr"]

        # Best model por Val_Acc (mantendo sua lógica)
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pth"))

        epoch_time = time.time() - epoch_start

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    epoch + 1,
                    f"{train_loss:.4f}",
                    f"{train_acc:.4f}",
                    f"{train_eval_loss:.4f}",
                    f"{train_eval_acc:.4f}",
                    f"{val_loss:.4f}",
                    f"{val_acc:.4f}",
                    "" if lr_backbone is None else f"{lr_backbone:.6g}",
                    "" if lr_head is None else f"{lr_head:.6g}",
                    f"{epoch_time:.2f}",
                ]
            )

    total_time = time.time() - since
    print(f"\nTreinamento completo em {total_time // 60:.0f}m {total_time % 60:.0f}s")
    print(f"Melhor Acurácia Validação: {best_acc:.4f}")

    # Salva pesos finais e melhores
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), os.path.join(run_dir, "best_model_final_loaded.pth"))
    torch.save(
        copy.deepcopy(model_state),
        os.path.join(run_dir, "init_imagenet_loaded_state.pth"),
    )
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

    # Head training
    parser.add_argument("--lr", type=float, default=0.001)

    # Sugestões aplicadas
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    # Fine-tuning com LR discriminativo
    parser.add_argument("--ft_lr_backbone", type=float, default=3e-5)
    parser.add_argument("--ft_lr_head", type=float, default=3e-4)

    args = parser.parse_args()
    train_model(args)
