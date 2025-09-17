## MOT3 - Conversão VisDrone → YOLO, Treinamento e Avaliação

Este repositório contém o script `mot3.py`, um utilitário completo em Python para:
- Conversão de um subconjunto do dataset VisDrone (MOT) para o formato YOLO (detecção).
- Treinamento de modelos YOLO (Ultralytics) usando o dataset convertido.
- Avaliação detalhada do modelo (métricas, gráficos, relatório HTML) e comparações entre modelos.

O código foi otimizado para execução no Google Colab (com Google Drive), mas também pode ser adaptado para ambiente local.


## Estrutura do Script

O arquivo `mot3.py` está dividido em três blocos principais:
- Conversor VisDrone → YOLO (compacto): classes `Config`, `DataManager`, `AnnotationProcessor`, `ImageProcessor`, `VisDroneConverter` e a `main()` correspondente.
- Pipeline de Treinamento YOLO: classes `TrainingConfig`, `DatasetValidator`, `YOLOTrainer`, `ModelEvaluator` e funções `run_complete_training_pipeline()`, `quick_train()` e `resume_training()`.
- Sistema de Avaliação e Relatórios: classes `MetricsConfig`, `YOLOMetricsCalculator`, `MetricsVisualizer`, `MetricsReportGenerator`, `CompleteEvaluationPipeline`, além de utilidades como `quick_evaluation()` e `evaluate_trained_model()`.


## Pré‑requisitos

- Python 3.9+
- GPU CUDA (recomendado) para treino e avaliação rápidos
- Google Colab (recomendado) com Google Drive montado
- Pacotes Python principais:
  - ultralytics, torch/torchvision
  - polars, numpy, pillow, tqdm
  - matplotlib, seaborn, pandas, pyyaml
  - scikit-learn, opencv-python

No Colab, o próprio script tenta instalar o `ultralytics` quando ausente. Em ambiente local, instale manualmente:

```bash
pip install ultralytics torch torchvision polars numpy pillow tqdm matplotlib seaborn pandas pyyaml scikit-learn opencv-python
```


## Estrutura esperada do Dataset (Google Drive)

O script assume (por padrão) a seguinte estrutura no Google Drive:
```
/MyDrive/visdrone_mot/
  └─ yolov8_detection/
     ├─ MOT-TRAIN/
     │  ├─ sequences/
     │  │  └─ <SEQ_ID>/
     │  │     ├─ 000001.jpg
     │  │     └─ ...
     │  └─ annotations/
     │     └─ <SEQ_ID>.txt
     └─ MOT-VAL/
        ├─ sequences/
        └─ annotations/
```
O conversor copiará apenas um subconjunto (configurável) para o armazenamento local do Colab.


## Saídas Geradas

- Dataset YOLO convertido (por padrão em `/content/visdrone_yolo` e backup em `/content/drive/MyDrive/visdrone_mot/visdrone_yolo`):
  - `images/train`, `images/val`, `labels/train`, `labels/val`
  - `dataset.yaml` (com classes mapeadas)
- Treinamento (Ultralytics):
  - Diretório `runs/detect/...` com métricas, gráficos e pesos `best.pt`/`last.pt`
  - Cópias dos pesos no Drive: `/content/drive/MyDrive/visdrone_weights/`
- Avaliação:
  - Métricas e gráficos em `/content/drive/MyDrive/visdrone_metrics/` (por padrão)
  - Relatório HTML: `evaluation_report.html`


## Mapeamento de Classes (VisDrone → YOLO)

- 1, 2 → 0: `person`
- 4 → 1: `car`
- 5 → 2: `van`
- 6 → 3: `truck`
- 9 → 4: `bus`
- 10 → 5: `motorcycle`

`nc = 6` e `names = [person, car, van, truck, bus, motorcycle]` no `dataset.yaml`.


## Como Usar (Colab)

1) Montar Google Drive e preparar ambiente (o script já ajuda nisso):
- Certifique‑se de que a pasta do VisDrone está em `MyDrive/visdrone_mot/yolov8_detection`.

2) Conversão VisDrone → YOLO (subset compacto):
```python
# Executa o conversor compacto e gera dataset YOLO + dataset.yaml
from mot3 import main as converter_main
converter_main()
```

3) Treinamento YOLO (pipeline completo):
```python
from mot3 import run_complete_training_pipeline
run_complete_training_pipeline()
```

4) Avaliação do modelo treinado (gera métricas e relatório):
```python
from mot3 import evaluate_trained_model
evaluate_trained_model()
```

5) Inferência rápida com pesos treinados (exemplo):
```python
from ultralytics import YOLO
model = YOLO('/content/drive/MyDrive/visdrone_weights/visdrone_best.pt')
results = model('/caminho/para/sua_imagem.jpg')
```


## Como Usar (Ambiente Local)

- Ajuste os caminhos padrão nas classes `Config`, `TrainingConfig` e `MetricsConfig` para caminhos locais.
- Garanta que a estrutura do dataset siga o padrão mostrado acima.
- Instale as dependências listadas em Pré‑requisitos.
- Execute as mesmas funções de conversão, treinamento e avaliação.

Dica: se não usa Google Drive, desative cópias/backup no `DataManager.backup_to_drive()` ou redefina os caminhos de saída para diretórios locais.


## Parâmetros Úteis

- Conversão (`Config`):
  - `max_sequences` (padrão 5), `max_images_per_sequence` (padrão 50), `train_val_split` (padrão 0.8)
- Treinamento (`TrainingConfig`):
  - `epochs`, `batch_size`, `img_size`, `patience`, `base_model` (ex.: `yolov8n.pt`), `device`
  - Hiperparâmetros: `lr0`, `momentum`, `weight_decay`, `warmup_epochs`
- Avaliação (`MetricsConfig`):
  - `conf_threshold`, `iou_threshold`, `max_det`, `results_dir`


## Funções Rápidas

- `quick_train(epochs=20, batch_size=16)`: executa o pipeline de treino com ajustes rápidos.
- `resume_training(weights_path, additional_epochs=10)`: retoma o treino a partir de pesos existentes.
- `quick_evaluation(model_path, dataset_yaml)`: executa a avaliação e gera artefatos.


## Problemas Comuns (Troubleshooting)

- Caminhos do Drive não encontrados: confirme que o Drive está montado e que as pastas seguem os nomes/caminhos esperados.
- Memória/tempo no Colab: reduza `max_sequences`, `max_images_per_sequence`, `epochs`, ou use o modelo `yolov8n.pt`.
- `dataset.yaml` inválido: use `DatasetValidator.fix_yaml_paths()` após a conversão.
- Falta de GPU: o script funciona em CPU, porém o treinamento será lento. Considere reduzir batch/épocas.


## Licença

Este projeto é disponibilizado para fins educacionais e de pesquisa. Verifique as licenças do dataset VisDrone e do Ultralytics YOLO antes do uso comercial.
