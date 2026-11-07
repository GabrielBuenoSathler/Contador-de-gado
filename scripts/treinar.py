#!/usr/bin/env python3
"""Treina YOLO com pesos pré-treinados ou inicialização aleatória."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gado_identifier.caminhos import RAIZ_PROJETO
from gado_identifier.detector import carregar_modelo


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Preset YAML de treinamento; argumentos CLI têm prioridade.")
    parser.add_argument("data", type=Path, nargs="?", help="Caminho do data.yaml do dataset.")
    parser.add_argument("--modelo", default="yolov8n.pt")
    parser.add_argument("--from-scratch", action="store_true",
                        help="Inicialização aleatória; exige arquitetura .yaml, sem pesos .pt.")
    parser.add_argument("--accept-dataset-draft", action="store_true",
                        help="Uso experimental explicitamente autorizado de rótulos fornecidos; não registra revisão humana.")
    parser.add_argument("--project", type=Path, help="Diretório de saída dos novos treinos.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default=None, help="Ex.: cpu ou 0 para GPU.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--freeze", type=int, default=0, help="Número de camadas congeladas.")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--name", default="gado")
    parser.add_argument("--threads", type=int, default=4, help="Threads do PyTorch na CPU.")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                        help="Ativa precisão mista na GPU (--no-amp para desativar).")
    parser.add_argument("--dry-run", action="store_true", help="Mostra os parâmetros sem carregar o modelo ou treinar.")
    parser.add_argument("--avaliar-teste", action="store_true", help="Avalia best.pt no split test após treinar.")
    parser.add_argument("--mosaic", type=float, default=None)
    parser.add_argument("--mixup", type=float, default=None)
    parser.add_argument("--fliplr", type=float, default=None)
    parser.add_argument("--degrees", type=float, default=None)
    parser.add_argument("--translate", type=float, default=None)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--hsv-h", type=float, default=None)
    parser.add_argument("--hsv-s", type=float, default=None)
    parser.add_argument("--hsv-v", type=float, default=None)

    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        import yaml

        try:
            config = yaml.safe_load(preliminary.config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            parser.error(f"Não foi possível ler a configuração: {exc}")
        allowed = {"data", "model", "epochs", "imgsz", "batch", "device", "workers",
                   "freeze", "patience", "name", "threads", "amp", "from_scratch", "project",
                   "mosaic", "mixup", "fliplr", "degrees", "translate", "scale",
                   "hsv_h", "hsv_s", "hsv_v"}
        if not isinstance(config, dict) or set(config) - allowed:
            parser.error(f"Configuração deve ser um mapa com estas chaves: {', '.join(sorted(allowed))}")
        if "model" in config:
            config["modelo"] = config.pop("model")
        # Caminhos do preset são relativos à raiz do checkout, independentemente do cwd.
        for key in ("data", "modelo", "project"):
            if key in config:
                value = Path(config[key])
                if not value.is_absolute() and (key == "data" or value.parent != Path(".")):
                    value = RAIZ_PROJETO / value
                config[key] = str(value) if key == "modelo" else value
        # nargs='?' usa None para o positional ausente; mantenha o default configurado.
        parser.set_defaults(**config)
    args = parser.parse_args(argv)
    if args.data is None:
        parser.error("Informe o data.yaml como argumento ou na configuração --config.")
    if not args.data.is_file():
        parser.error(f"Dataset não encontrado: {args.data}")
    if args.from_scratch and Path(args.modelo).suffix.lower() not in {".yaml", ".yml"}:
        parser.error("--from-scratch exige uma arquitetura .yaml, como yolov8l.yaml.")
    if args.from_scratch and args.freeze:
        parser.error("Não congele camadas com pesos aleatórios; use --freeze 0.")

    options = dict(
        data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device,
        project=str((args.project or RAIZ_PROJETO / "saidas" / "treinos").resolve()), name=args.name,
        workers=args.workers, freeze=args.freeze, patience=args.patience,
        seed=42, deterministic=True, optimizer="AdamW", lr0=0.001,
        amp=args.amp, close_mosaic=min(5, args.epochs),
    )
    for key in ("mosaic", "mixup", "fliplr", "degrees", "translate", "scale", "hsv_h", "hsv_s", "hsv_v"):
        value = getattr(args, key)
        if value is not None:
            options[key] = value
    if args.from_scratch:
        options["pretrained"] = False
        options["resume"] = False
    if args.dry_run:
        print(json.dumps({"model": args.modelo, **options}, indent=2))
        return 0

    # Versões mescladas podem conter rótulos fornecidos ainda não revisados.
    import yaml
    dataset_cfg = yaml.safe_load(args.data.read_text(encoding="utf-8")) or {}
    dataset_root = Path(dataset_cfg.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = args.data.resolve().parent / dataset_root
    manifest_path = dataset_root / "manifesto.json"
    dataset_use = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pending = any(r.get("reviewed") is False for r in manifest.get("records", []))
        if (manifest.get("training_ready") is False or pending) and not args.accept_dataset_draft:
            parser.error("Dataset mesclado ainda não liberado para treino: revise as anotações "
                         "e resolva os bloqueios registrados em manifesto.json.")
        if args.accept_dataset_draft:
            import hashlib
            dataset_use = dict(mode="experimental_supplied_annotations",
                human_review_claimed=False, manifest=str(manifest_path),
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                original_training_ready=manifest.get("training_ready"),
                manifest_status=manifest.get("status"),
                review_records_present=bool(manifest.get("records")),
                pending_review_images=(sum(r.get("reviewed") is False for r in manifest["records"])
                                       if manifest.get("records") else None),
                dataset_blockers=manifest.get("training_blockers", []))
            print(json.dumps({"dataset_use":dataset_use}), flush=True)

    import torch

    if args.device is not None and str(args.device).lower() not in {"cpu", "mps"}:
        if not torch.cuda.is_available():
            parser.error("GPU CUDA solicitada, mas indisponível. Verifique a GPU NVIDIA, o driver e o PyTorch com CUDA.")
    torch.set_num_threads(args.threads)
    modelo = carregar_modelo(args.modelo)
    modelo.add_callback("on_pretrain_routine_start", lambda trainer: torch.set_num_threads(args.threads))
    if dataset_use is not None:
        modelo.add_callback("on_train_start", lambda trainer:
            (Path(trainer.save_dir)/"dataset_use.json").write_text(json.dumps(dataset_use, indent=2), encoding="utf-8"))
    modelo.train(**options)
    if args.avaliar_teste:
        best = modelo.trainer.best
        resultado = carregar_modelo(str(best)).val(
            data=str(args.data.resolve()), split="test", device=args.device,
            imgsz=args.imgsz, batch=args.batch, workers=args.workers,
            project=str(best.parent.parent), name="teste",
        )
        (best.parent.parent / "metricas_teste.json").write_text(
            json.dumps(resultado.results_dict, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
