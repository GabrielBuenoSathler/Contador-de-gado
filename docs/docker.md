# Docker

A imagem contém o código e as dependências. Datasets, pesos e resultados ficam
fora da imagem, em volumes do checkout, para que a mesma configuração funcione
na máquina local e no `blackswan`.

## Construir

```bash
docker compose build
```

## Verificar a instalação

```bash
docker compose run --rm app python -c 'import torch, ultralytics; print(torch.__version__, torch.cuda.is_available())'
```

Na máquina com NVIDIA, instale o NVIDIA Container Toolkit e use o override de
GPU. A imagem usa o mesmo ambiente Python; a visibilidade da CUDA vem do driver
do host.

## Treinar na GPU

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm trainer \
  python scripts/treinar.py \
  dados/dataset/cattle_combined_v1/data.yaml \
  --modelo modelos/yolov8n.pt --epochs 50 --imgsz 768 --batch 8 \
  --device 0 --workers 4 --amp --mosaic 1.0 --mixup 0.05 \
  --fliplr 0.5 --degrees 5 --translate 0.1 --scale 0.4 \
  --name cattle_combined_docker --project saidas/treinos
```

## Treinar na CPU

```bash
docker compose run --rm trainer python scripts/treinar.py \
  dados/dataset/cattle_combined_v1/data.yaml \
  --modelo modelos/yolov8n.pt --epochs 1 --imgsz 320 \
  --batch 8 --device cpu --name cattle_cpu --project saidas/treinos
```

O `best.pt`, logs e métricas aparecem nas pastas montadas do host. Não coloque
datasets grandes no Dockerfile: copie-os para `dados/` e monte o volume.
