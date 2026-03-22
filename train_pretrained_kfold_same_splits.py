import os
import argparse
import copy
import time
import math
import numpy as np
import csv
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.model_selection import StratifiedKFold

# ==============================================================================
# 1. ARQUITETURA CUSTOMIZADA (BASELINE VS PROPOSED)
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
                [6, 128, 1, 1],
            ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = 512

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
        else:  # proposed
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
# 2. SPLITS K-FOLD (CSV PERSISTENTE)
# ==============================================================================


def get_splits_csv_path(args):
    """
    Arquivo de splits depende apenas do número de folds.
    Fica ao lado do script (diretório atual de execução).
    """
    return os.path.join(os.getcwd(), f"kfold_splits_{args.folds}.csv")


def save_kfold_splits_csv(csv_path, train_val_pairs, n_samples, seed, folds):
    """
    Salva os índices de treino e validação por fold em um CSV simples.
    Formato:
      meta,n_samples,<int>
      meta,folds,<int>
      meta,seed,<int>
      fold,fold_id,split,idx
      fold,1,train,12
      fold,1,train,98
      fold,1,val,7
      ...
    """
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["meta", "n_samples", int(n_samples)])
        w.writerow(["meta", "folds", int(folds)])
        w.writerow(["meta", "seed", int(seed)])
        w.writerow(["fold", "fold_id", "split", "idx"])
        for fold_id, (train_idx, val_idx) in enumerate(train_val_pairs, start=1):
            for i in train_idx:
                w.writerow(["fold", fold_id, "train", int(i)])
            for i in val_idx:
                w.writerow(["fold", fold_id, "val", int(i)])


def load_kfold_splits_csv(csv_path, expected_n_samples, expected_folds):
    """
    Lê o CSV e retorna lista [(train_idx, val_idx), ...] com np.ndarray.
    Faz checagens básicas de consistência.
    """
    meta = {}
    folds_dict = {}  # fold_id -> {"train": [], "val": []}

    with open(csv_path, "r", newline="") as f:
        r = csv.reader(f)
        header_seen = False
        for row in r:
            if not row:
                continue
            if row[0] == "meta":
                # meta,key,value
                if len(row) >= 3:
                    meta[row[1]] = row[2]
                continue
            if row[0] == "fold":
                # fold,fold_id,split,idx
                if row[1] == "fold_id" and row[2] == "split" and row[3] == "idx":
                    header_seen = True
                    continue
                if not header_seen:
                    # se por algum motivo o cabeçalho não apareceu, ainda assim tenta parsear
                    pass
                fold_id = int(row[1])
                split = row[2]
                idx = int(row[3])
                folds_dict.setdefault(fold_id, {"train": [], "val": []})
                if split not in ("train", "val"):
                    raise ValueError(f"Split inválido no CSV: {split}")
                folds_dict[fold_id][split].append(idx)

    # Checagens
    n_samples_in_file = int(meta.get("n_samples", -1))
    folds_in_file = int(meta.get("folds", -1))

    if n_samples_in_file != int(expected_n_samples):
        raise ValueError(
            f"CSV de splits foi gerado para n_samples={n_samples_in_file}, "
            f"mas o dataset atual tem n_samples={expected_n_samples}."
        )

    if folds_in_file != int(expected_folds):
        raise ValueError(
            f"CSV de splits foi gerado para folds={folds_in_file}, "
            f"mas você pediu folds={expected_folds}."
        )

    # Monta lista ordenada por fold_id
    train_val_pairs = []
    for fold_id in range(1, expected_folds + 1):
        if fold_id not in folds_dict:
            raise ValueError(f"Fold {fold_id} não encontrado no CSV.")
        train_idx = np.array(folds_dict[fold_id]["train"], dtype=np.int64)
        val_idx = np.array(folds_dict[fold_id]["val"], dtype=np.int64)

        # checagem simples: sem interseção
        if np.intersect1d(train_idx, val_idx).size > 0:
            raise ValueError(f"Fold {fold_id} tem interseção entre train e val no CSV.")

        train_val_pairs.append((train_idx, val_idx))

    return train_val_pairs, meta


def get_or_create_kfold_splits(args, targets):
    """
    Se existir o CSV (kfold_splits_{folds}.csv), lê e retorna.
    Se não existir, gera com StratifiedKFold (seed fixo), salva e retorna.
    """
    csv_path = get_splits_csv_path(args)
    n_samples = len(targets)
    seed = 42  # mantém o mesmo random_state original

    if os.path.exists(csv_path):
        print(f"[INFO] Encontrado CSV de splits: {csv_path} -> carregando...")
        train_val_pairs, meta = load_kfold_splits_csv(
            csv_path, expected_n_samples=n_samples, expected_folds=args.folds
        )
        print(
            f"[INFO] Splits carregados (folds={meta.get('folds')}, seed={meta.get('seed')})."
        )
        return train_val_pairs, csv_path

    print(f"[INFO] CSV de splits não encontrado. Gerando e salvando em: {csv_path}")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)

    train_val_pairs = []
    for train_idx, val_idx in skf.split(np.zeros(n_samples), targets):
        train_val_pairs.append((train_idx, val_idx))

    save_kfold_splits_csv(
        csv_path=csv_path,
        train_val_pairs=train_val_pairs,
        n_samples=n_samples,
        seed=seed,
        folds=args.folds,
    )
    print("[INFO] Splits gerados e salvos com sucesso.")
    return train_val_pairs, csv_path


# ==============================================================================
# 3. FUNÇÕES DE TREINAMENTO K-FOLD
# ==============================================================================


def train_kfold(args):
    # Configurar diretórios
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base_run_dir = f"runs_kfold/{args.mode}_{run_id}"
    os.makedirs(base_run_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Iniciando K-Fold Training ({args.folds} folds) no dispositivo: {device}")
    print(f"Modo: {args.mode.upper()}")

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

    # Carregar dataset completo
    full_dataset = datasets.ImageFolder(args.data_dir)
    classes = full_dataset.classes
    targets = full_dataset.targets
    print(f"Total de imagens: {len(full_dataset)}")
    print(f"Classes: {classes}")

    # ----- NOVO: SPLITS PERSISTENTES EM CSV -----
    train_val_pairs, splits_csv_path = get_or_create_kfold_splits(args, targets)
    print(f"[INFO] Usando splits do arquivo: {splits_csv_path}")

    # Loop pelos Folds
    for fold_idx, (train_idx, val_idx) in enumerate(train_val_pairs):
        print(f"\n{'='*40}")
        print(f"FOLD {fold_idx+1}/{args.folds}")
        print(f"{'='*40}")

        fold_dir = os.path.join(base_run_dir, f"fold_{fold_idx+1}")
        os.makedirs(fold_dir, exist_ok=True)

        # Samplers e Loaders
        train_subsampler = SubsetRandomSampler(train_idx)
        val_subsampler = SubsetRandomSampler(val_idx)

        # Datasets com transforms diferentes (train com augmentação; val sem)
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

        # Inicializar Modelo
        model = MobileNetV2(
            num_classes=len(classes), mode=args.mode, init_weights=False
        ).to(device)

        # Carregar Pesos ImageNet (apenas as partes compatíveis)
        print("[INFO] Carregando pesos ImageNet...")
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

        # Configuração de Treino
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4)

        best_model_wts = copy.deepcopy(model.state_dict())
        best_acc = 0.0

        # Loop de Épocas
        for epoch in range(args.epochs):
            print(f"Epoch {epoch+1}/{args.epochs}", end="\r")

            for phase in ["train", "val"]:
                if phase == "train":
                    model.train()
                else:
                    model.eval()

                running_loss = 0.0
                running_corrects = 0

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
                    running_corrects += torch.sum(preds == labels.data)

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]

                # Salvar melhor modelo
                if phase == "val" and epoch_acc > best_acc:
                    best_acc = epoch_acc.item()
                    best_model_wts = copy.deepcopy(model.state_dict())

        print(f"\nFold {fold_idx+1} Finalizado. Melhor Val Acc: {best_acc:.4f}")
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
