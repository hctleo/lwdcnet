import os
import shutil
import random
import glob
from pathlib import Path

# ==============================================================================
# CONFIGURAÇÕES
# ==============================================================================

# Onde estão as imagens originais de teste
TEST_DATASET_DIR = "../datasets/RIAWELC_weld_cls/test"

# Caminhos base dos resultados (apontando para a pasta correta do Grad-CAM++)
PATH_BASELINE = "./runs/_baseline/xai_w_overlay/gradcamplusplus"
PATH_PROPOSED = "./runs/_proposed/xai_w_overlay/gradcamplusplus"

# Onde salvar a seleção
OUTPUT_DIR = "./SELECAO_COMPARATIVA_XAI_PP"

# Quantidade de imagens por classe
SAMPLES_PER_CLASS = 10

# Extensões de imagem para buscar no dataset original
IMG_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]

# ==============================================================================
# FUNÇÕES
# ==============================================================================


def find_xai_file(base_path, type_folder, img_stem):
    """
    Busca robusta lidando com estrutura de pastas profunda e caracteres especiais.

    base_path: ex: ./runs/_baseline/xai_w_overlay/gradcamplusplus
    type_folder: 'heatmap' ou 'overlay'
    img_stem: nome do arquivo sem extensão (ex: 'bam5...[3][10]')
    """

    # 1. Escapar caracteres especiais (como [ ] ) para o glob não confundir com regex
    safe_stem = glob.escape(img_stem)

    # 2. Padrão de busca:
    # Procura recursivamente (**) pela pasta type_folder e depois pelo arquivo
    search_pattern = os.path.join(
        base_path, "**", type_folder, "**", f"{safe_stem}_Pred_*.jpg"
    )

    # Busca recursiva
    files = glob.glob(search_pattern, recursive=True)

    if files:
        return files[0]  # Retorna o primeiro encontrado

    return None


def main():
    # Limpa diretório de saída se existir
    if os.path.exists(OUTPUT_DIR):
        try:
            shutil.rmtree(OUTPUT_DIR)
        except OSError as e:
            print(f"Erro ao limpar pasta antiga: {e}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Obter classes do dataset de teste
    if not os.path.exists(TEST_DATASET_DIR):
        print(f"ERRO: Pasta de dataset não encontrada: {TEST_DATASET_DIR}")
        return

    classes = [
        d
        for d in os.listdir(TEST_DATASET_DIR)
        if os.path.isdir(os.path.join(TEST_DATASET_DIR, d))
    ]
    classes.sort()

    print(f"Classes encontradas: {classes}")
    print("-" * 50)

    total_copied = 0

    for cls in classes:
        print(f"Processando classe: {cls}")

        # Cria pasta da classe no output
        cls_output_dir = os.path.join(OUTPUT_DIR, cls)
        os.makedirs(cls_output_dir, exist_ok=True)

        # Listar todas as imagens originais dessa classe
        cls_source_dir = os.path.join(TEST_DATASET_DIR, cls)
        all_images = []
        for ext in IMG_EXTENSIONS:
            all_images.extend(glob.glob(os.path.join(cls_source_dir, ext)))

        if not all_images:
            print(f"  AVISO: Nenhuma imagem encontrada em {cls_source_dir}")
            continue

        # Selecionar 10 aleatórias (ou todas se tiver menos que 10)
        selected_images = random.sample(
            all_images, min(len(all_images), SAMPLES_PER_CLASS)
        )

        for i, original_img_path in enumerate(selected_images):
            img_name = os.path.basename(original_img_path)
            img_stem = os.path.splitext(img_name)[0]

            # Prefixo para ordenar os arquivos (01, 02, etc)
            prefix = f"{i+1:02d}_{img_stem}"

            # Copiar Original
            shutil.copy2(
                original_img_path,
                os.path.join(cls_output_dir, f"{prefix}_0_ORIGINAL.jpg"),
            )

            # --- BASELINE ---
            base_hm = find_xai_file(PATH_BASELINE, "heatmap", img_stem)
            base_ov = find_xai_file(PATH_BASELINE, "overlay", img_stem)

            if base_hm:
                shutil.copy2(
                    base_hm,
                    os.path.join(cls_output_dir, f"{prefix}_1_Base_Heatmap.jpg"),
                )
            else:
                # Opcional: printar apenas se não achar, para debugging
                # print(f"  [MISSING] Baseline Heatmap para: {img_stem}")
                pass

            if base_ov:
                shutil.copy2(
                    base_ov,
                    os.path.join(cls_output_dir, f"{prefix}_1_Base_Overlay.jpg"),
                )

            # --- PROPOSED ---
            prop_hm = find_xai_file(PATH_PROPOSED, "heatmap", img_stem)
            prop_ov = find_xai_file(PATH_PROPOSED, "overlay", img_stem)

            if prop_hm:
                shutil.copy2(
                    prop_hm,
                    os.path.join(cls_output_dir, f"{prefix}_2_Prop_Heatmap.jpg"),
                )

            if prop_ov:
                shutil.copy2(
                    prop_ov,
                    os.path.join(cls_output_dir, f"{prefix}_2_Prop_Overlay.jpg"),
                )

            total_copied += 1

    print("-" * 50)
    print("Processo concluído!")
    print(f"As imagens foram organizadas em: {os.path.abspath(OUTPUT_DIR)}")
    if total_copied == 0:
        print(
            "\nERRO CRÍTICO: Nenhuma imagem foi copiada. Verifique se os caminhos 'runs' e 'datasets' estão corretos."
        )


if __name__ == "__main__":
    main()
