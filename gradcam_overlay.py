import os
import cv2
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import datasets, transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# ==============================================================================
# 1. ARQUITETURA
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
    def __init__(self, num_classes, width_mult=1.0):
        super().__init__()

        inverted_residual_setting = [
            # Baseline
            # [1, 16, 1, 1],
            # [6, 24, 2, 2],
            # [6, 32, 3, 2],
            # [6, 64, 4, 2],
            # [6, 96, 3, 1],
            # [6, 160, 3, 2],
            # [6, 320, 1, 1],
            # Proposto novo
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 128, 1, 1],
        ]

        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = 512  # 1280 no original

        features = [ConvBNReLU(3, input_channel, stride=2)]

        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(
                    InvertedResidual(input_channel, output_channel, stride, t)
                )
                input_channel = output_channel

        features.append(ConvBNReLU(input_channel, last_channel, kernel_size=1))
        self.features = nn.Sequential(*features)

        # baseline
        # self.classifier = nn.Sequential(
        #     nn.Dropout(0.2),
        #     nn.Linear(last_channel, num_classes),
        # )

        # proposed
        # self.classifier = nn.Sequential(
        #     nn.Linear(last_channel, 64),
        #     nn.BatchNorm1d(64),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(0.2),
        #     nn.Linear(64, num_classes),
        # )

        # Proposto novo

        self.classifier = nn.Sequential(
            nn.Linear(last_channel, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ==============================================================================
# 2. MAIN
# ==============================================================================


def cam_metrics(cam):
    cam = cam.astype(np.float64)
    cam_sum = cam.sum()

    if cam_sum > 0:
        p = cam / cam_sum
        entropy = -np.sum(p * np.log(p + 1e-12))
    else:
        entropy = 0.0

    thresh = 0.7 * cam.max()
    area_ratio = np.mean(cam >= thresh)

    return cam_sum, entropy, area_ratio


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    dataset = datasets.ImageFolder(args.test_dir, transform=transform)
    class_names = dataset.classes
    print(f"Classes encontradas: {class_names}")

    model = MobileNetV2(
        num_classes=len(class_names),
        width_mult=args.width_mult,
    )

    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device).eval()

    target_layers = [model.features[-1]]
    cam_algo = GradCAM(model=model, target_layers=target_layers)

    base_out_dir = os.path.join(
        os.path.dirname(args.model_path), "xai_w_overlay", "gradcamplusplus"
    )
    # Cria diretórios base
    os.makedirs(os.path.join(base_out_dir, "overlay"), exist_ok=True)
    os.makedirs(os.path.join(base_out_dir, "heatmap"), exist_ok=True)

    metrics = []

    print(f"Gerando Grad-CAM para {len(dataset)} imagens...")

    for idx in range(len(dataset)):
        img_tensor, label_idx = dataset[idx]
        input_tensor = img_tensor.unsqueeze(0).to(device)

        real_class = class_names[label_idx]
        img_path = dataset.samples[idx][0]
        img_name = os.path.basename(img_path)

        # Carrega e prepara imagem para visualização
        rgb_img = cv2.imread(img_path)[:, :, ::-1]
        rgb_img = cv2.resize(rgb_img, (224, 224))
        rgb_img = np.float32(rgb_img) / 255.0

        with torch.no_grad():
            output = model(input_tensor)

        pred_idx = output.argmax(dim=1).item()
        pred_class = class_names[pred_idx]

        targets = [ClassifierOutputTarget(pred_idx)]

        # Gera o CAM em escala de cinza (float 0.0 a 1.0)
        grayscale_cam = cam_algo(input_tensor=input_tensor, targets=targets)[0]

        # Métricas
        energy, entropy, area_ratio = cam_metrics(grayscale_cam)
        is_correct = pred_idx == label_idx

        metrics.append(
            {
                "real": real_class,
                "pred": pred_class,
                "correct": is_correct,
                "energy": energy,
                "entropy": entropy,
                "area_ratio": area_ratio,
            }
        )

        # ---------------------------------------------------------
        # 1. GERAÇÃO DO OVERLAY (60% Imagem, 40% Heatmap)
        # ---------------------------------------------------------
        # image_weight=0.6 significa que a imagem original terá peso 0.6
        overlay_img = show_cam_on_image(
            rgb_img, grayscale_cam, use_rgb=True, image_weight=0.6
        )

        # ---------------------------------------------------------
        # 2. GERAÇÃO DO HEATMAP ISOLADO
        # ---------------------------------------------------------
        # Converte 0-1 para 0-255 uint8
        heatmap_uint8 = np.uint8(255 * grayscale_cam)
        # Aplica o colormap JET (padrão do grad-cam)
        # Nota: applyColorMap retorna em BGR
        heatmap_only = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        # ---------------------------------------------------------
        # DEFINIÇÃO DOS CAMINHOS DE SAÍDA
        # ---------------------------------------------------------

        # Define a estrutura de subpastas (correct/Classe ou errors/Real_as_Pred)
        if is_correct:
            rel_path = os.path.join("correct", real_class)
        else:
            rel_path = os.path.join("errors", f"{real_class}_as_{pred_class}")

        # Cria caminhos completos
        out_dir_overlay = os.path.join(base_out_dir, "overlay", rel_path)
        out_dir_heatmap = os.path.join(base_out_dir, "heatmap", rel_path)

        os.makedirs(out_dir_overlay, exist_ok=True)
        os.makedirs(out_dir_heatmap, exist_ok=True)

        save_name = f"{os.path.splitext(img_name)[0]}_Pred_{pred_class}.jpg"

        # Salva Overlay (converte RGB->BGR para OpenCV)
        cv2.imwrite(
            os.path.join(out_dir_overlay, save_name),
            cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR),
        )

        # Salva Heatmap (já está em BGR devido ao applyColorMap)
        cv2.imwrite(os.path.join(out_dir_heatmap, save_name), heatmap_only)

        # Limpeza
        del input_tensor, output, grayscale_cam
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ==========================
    # RELATÓRIO TXT
    # ==========================

    report_path = os.path.join(base_out_dir, "xai_report.txt")
    with open(report_path, "w") as f:

        def write_stats(title, subset):
            if not subset:
                return
            e = np.array([m["energy"] for m in subset])
            h = np.array([m["entropy"] for m in subset])
            a = np.array([m["area_ratio"] for m in subset])
            f.write(f"\n{title}\n")
            f.write(f"Energy      : {e.mean():.4f} ± {e.std():.4f}\n")
            f.write(f"Entropy     : {h.mean():.4f} ± {h.std():.4f}\n")
            f.write(f"Area ratio  : {a.mean():.4f} ± {a.std():.4f}\n")

        write_stats("GLOBAL", metrics)
        write_stats("ACERTOS", [m for m in metrics if m["correct"]])
        write_stats("ERROS", [m for m in metrics if not m["correct"]])

        for cls in class_names:
            write_stats(
                f"CLASSE REAL = {cls}",
                [m for m in metrics if m["real"] == cls],
            )

    print("Processo finalizado.")
    print(f"Resultados salvos em: {base_out_dir}")
    print(f"  -> {os.path.join(base_out_dir, 'overlay')}")
    print(f"  -> {os.path.join(base_out_dir, 'heatmap')}")
    print(f"Relatório XAI salvo em: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Grad-CAM MobileNetV2")
    parser.add_argument("--test_dir", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--width_mult", type=float, default=1.0)
    args = parser.parse_args()

    main(args)
