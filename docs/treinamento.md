# Preparação e treinamento

Execute os comandos abaixo na raiz do repositório. O dataset e os pesos não acompanham o código.

Coloque o dataset anotado em `dados/dataset/`. O arquivo `data.yaml` deve apontar
para as imagens e declarar a classe como `cow`, usada pelo filtro do projeto.
O script não baixa nem anota datasets automaticamente.

Para preparar o arquivo local `Cattle_drone_images_042024.zip`:

```bash
.venv/bin/python scripts/preparar_dataset.py dados/dataset/Cattle_drone_images_042024.zip
```

O preparador associa as imagens às anotações YOLO pelo nome, valida as caixas,
reduz o maior lado para 960 pixels e cria `dados/dataset/cattle_yolo/data.yaml`.
A divisão aproximada de 70%/15%/15% mantém cada combinação de fazenda e data
inteiramente em treino, validação ou teste. O `manifesto.json` registra a divisão
reproduzível e a origem de cada imagem. Imagens com anotação vazia são mantidas
como exemplos de fundo; todas as caixas existentes são da classe `cow`.
Anotações sem imagem correspondente são registradas em `labels_without_images`
no manifesto e excluídas do treino.

```bash
python scripts/treinar.py dados/dataset/data.yaml --modelo yolov8n.pt --epochs 100 --imgsz 960 --batch 4
```

Para um treino inicial na CPU com o dataset preparado e avaliação final no teste:

```bash
YOLO_CONFIG_DIR="$PWD/saidas/config/ultralytics" MPLCONFIGDIR="$PWD/saidas/config/matplotlib" \
  .venv/bin/python scripts/treinar.py dados/dataset/cattle_yolo/data.yaml \
  --modelo modelos/yolov8n.pt --epochs 10 --imgsz 640 --batch 8 \
  --device cpu --threads 8 --freeze 10 --patience 5 \
  --name cattle_drone_cpu --avaliar-teste
```

Esse ajuste usa AdamW, taxa inicial de 0,001 e semente 42. `--freeze 10`
preserva as dez primeiras camadas do modelo pré-treinado, reduzindo o custo
na CPU. As métricas do teste ficam em `metricas_teste.json`, junto dos pesos
e das curvas do treino. Para comparar novos ajustes, use a validação e reserve
o teste para a avaliação final.

## Treinamento na GPU NVIDIA

O preset `configs/treino_gpu.yaml` usa a primeira GPU CUDA (`device: "0"`),
100 épocas, imagens de 960 pixels, batch 4 e precisão mista (`amp: true`).
Todas as camadas são ajustadas (`freeze: 0`). Requer uma GPU NVIDIA disponível
e uma instalação do PyTorch com suporte CUDA; o script verifica a disponibilidade
antes de carregar o modelo.

Na raiz do projeto, com as dependências instaladas:

```bash
YOLO_CONFIG_DIR="$PWD/saidas/config/ultralytics" MPLCONFIGDIR="$PWD/saidas/config/matplotlib" \
  .venv/bin/python scripts/treinar.py --config configs/treino_gpu.yaml
```

Para visualizar os parâmetros sem iniciar o treinamento ou exigir uma GPU:

```bash
.venv/bin/python scripts/treinar.py --config configs/treino_gpu.yaml --dry-run
```

Os caminhos definidos no preset são relativos à raiz do projeto. Opções da linha
de comando têm prioridade; por exemplo, para usar outra GPU ou reduzir o batch
quando a memória disponível for insuficiente:

```bash
.venv/bin/python scripts/treinar.py --config configs/treino_gpu.yaml --device 1 --batch 2
```

Use `--no-amp` para desativar precisão mista. O melhor peso será salvo em
`saidas/treinos/cattle_drone_gpu/weights/best.pt` (ou pasta numerada se já existir).
Acrescente `--avaliar-teste` apenas quando desejar a avaliação final no teste.

## Usar os pesos treinados

Treinos sem `--name` são salvos em `saidas/treinos/gado/` (ou uma pasta numerada em novas
execuções). Para usar os pesos resultantes:

```bash
python contador_ao_vivo.py dados/exemplos/video.mp4 --modelo saidas/treinos/gado/weights/best.pt
```


[Voltar ao README](../README.md)
