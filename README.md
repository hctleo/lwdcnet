# Resultados

Os resultados dos experimentos estão compactados num .zip no [drive hctleo.research](https://drive.google.com/file/d/1JXAvafzU_VGdkrgQPzH1H_-hHcIBcsj1/view?usp=drive_link)

Esse arquivo .zip contém as pastas runs, runs_fewshot e runs_kfold dos experimentos realizados até o dia 21/03/2026. Basicamente o que foi para a escrita da dissertação.

# Datasets

Os datasets estão compactados num .zip [drive hctleo.research](https://drive.google.com/file/d/1gbA4vi6g0yhGwHXkzAOM42-Pe1jZfwBU/view?usp=drive_link). Apenas comprimi a pasta 'datasets', deixando na mesma estrutura utilizada nos experimentos. Basta descomprimir e usar.

As pastas 'datasets/WELD-DERT-main/labeled_files/dataset1k' e 'datasets/WELD-DERT-main/labeled_files/dataset1k_parte2' são as utilizadas na comparação da capacidade de generalização dos modelos base e proposto, sendo a parte2 o conjunto de teste.

# Comandos de execução

## Treino

From scratch:

```
python3 train_from_scratch.py --train_dir "../datasets/RIAWELC_weld_cls/train" --val_dir "../datasets/RIAWELC_weld_cls/val" --epochs 50 --batch_size 32
```

Carregando os pesos da ImageNet:

```
python3 pretrained.py --train_dir "../datasets/RIAWELC_weld_cls/train" --val_dir "../datasets/RIAWELC_weld_cls/val" --epochs 30 --batch_size 32
```

Carregando os pesos da ImageNet e fazendo finetuning:

```
python3 pretrained_fine_tuning.py \
  --train_dir ../datasets/WELD-DERT-main/labeled_files/welddetr_dataset_split_mapped/train \
  --val_dir ../datasets/WELD-DERT-main/labeled_files/welddetr_dataset_split_mapped/val \
  --checkpoint runs/_proposto/best_model.pth \
  --epochs 20 \
  --freeze_epochs 3
```

Few-shot: Refinamento dos modelos com imagens da base nova

```
python3 train_few_shot.py \
 --data_dir ../datasets/WELD-DERT-main/labeled_files/dataset1k\
 --checkpoint ./runs/\_proposto/best_model.pth \
 --mode proposed \
 --runs 10 \
 --n_train 50 \
 --n_val 10
```

## Teste

```
python3 test.py --test_dir "../datasets/RIAWELC_weld_cls/test" --model_path "./runs/2025-12-30_23-19-30/best_model.pth" --train_metrics_csv "./runs/2025-12-30_23-19-30/metrics.csv"
```

Teste aplicando o bootsrap para calcular média e desvio padrão de um só modelo:

```
python3 test_bootstrap.py --test_dir "../datasets/RIAWELC_weld_cls/test" --model_path "./runs/2025-12-30_23-19-30/best_model.pth" --train_metrics_csv "./runs/2025-12-30_23-19-30/metrics.csv"
```

Few-shot: Teste do treinamento

```
python3 test_few_shot.py \
  --experiment_dir "mobilenetv2_ablation/runs_fewshot/proposed_fs_50shot_2026_01_04_01_56_12" \
  --test_dir "../datasets/WELD-DERT-main/labeled_files/dataset1k_parte2" \
  --mode proposed
```

## GradCAM++

- gradcam_pp.py -> código original, salva direto o heatmap em cima da imagem original
- gradcam_overlay -> código atualizado, salva o heatmap separado e o overlay (60% img | 40% heatmap)

TODO: Incluir a lógica de proposed ou baseline

```

python3 gradcam_pp.py \
 --test_dir ../datasets/RIAWELC_weld_cls/test \
 --model_path runs/2025-12-31_20-43-57/best_model.pth \
 --width_mult 1.0
```

# k-fold

Treino:

```

python3 train_pretrained_kfold.py \
 --data_dir "../datasets/riaweld_linda_cls" \
 --epochs 30 \
 --batch_size 32 \
 --folds 10 \
 --mode baseline
```

Teste:

```

python3 test_pretrained_kfold.py \
  --experiment_dir "./runs_kfold/baseline_2026-01-04_02-55-56" \
  --test_dir "../datasets/RIAWELC_weld_cls/test" \
  --mode baseline \
  --batch_size 32
```

Testar salvando as métricas de performance:

```

python3 test_kfold_performance.py \
  --experiment_dir "./runs_kfold/baseline_2026-01-04_02-55-56" \
  --test_dir "../datasets/RIAWELC_weld_cls/test" \
  --mode baseline \
  --batch_size 32
```

Geração de gráficos dos resultados:

```

python3 plot_results_kfold.py --run_dir runs/2026-01-03_16-12-40
```

# Contar parâmetros de GFLOPs

```
python3 count_params_gflops.py
```

# Treinar e testar com GEM

Treino:

```
python3 gem.py \
  --train_dir "../datasets/RIAWELC_weld_cls/train" \
  --val_dir "../datasets/RIAWELC_weld_cls/val" \
  --epochs 30 --batch_size 32 --freeze_epochs 5 \
  --lr 1e-3 --ft_lr 1e-4 \
  --gem_p_init 3.0 --gem_eps 1e-6
```

# Raspberry Pi

Testar modelo:

```
python3 raspi_test.py --experiment_dir "./_proposed_new" --test_dir "./test" --mode proposed --batch_size 1
```

# Bootstrap

test_baseline_bs.py
