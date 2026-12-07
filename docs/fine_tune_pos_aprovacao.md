# Fine-tuning após aprovação dos rótulos

O pacote `revisao_drone_v2_20261206_050849` ainda não é um `data.yaml` de treino: seus rótulos são drafts. Primeiro finalize a revisão e faça o gate:

```bash
.venv/bin/python /home/gabriel/.codex/skills/cattle-dataset/scripts/audit_review.py \
  dados/dataset/revisao_drone_v2_20261206_050849 --require-reviewed
```

Depois prepare uma versão de dataset com voos separados em `train`, `val` e `test`, preservando o holdout `11968386` apenas para avaliação final. O treino candidato deve usar GPU e registrar o checkpoint:

```bash
.venv/bin/python scripts/treinar.py \
  --config configs/treino_gpu.yaml \
  --modelo saidas/treinos/cattle_combined_rtx3060-2/weights/best.pt \
  --imgsz 960 --batch 4 --epochs 100 \
  --name cattle_overhead_finetune --avaliar-teste \
  dados/dataset/<versao_aprovada>/data.yaml
```

Compare o checkpoint novo com o baseline no mesmo conjunto e, separadamente, rode o voo holdout. Só declare melhoria se houver ground truth revisado e aumento simultâneo de recall/MAE de contagem sem perder o requisito de tempo real.
