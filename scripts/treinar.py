#!/usr/bin/env python3
"""Ajusta pesos pré-treinados usando um dataset YOLO anotado."""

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

    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        import yaml

        try:
            config = yaml.safe_load(preliminary.config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            parser.error(f"Não foi possível ler a configuração: {exc}")
        allowed = {"data", "model", "epochs", "imgsz", "batch", "device", "workers",
                   "freeze", "patience", "name", "threads", "amp"}
        if not isinstance(config, dict) or set(config) - allowed:
            parser.error(f"Configuração deve ser um mapa com estas chaves: {', '.join(sorted(allowed))}")
        if "model" in config:
            config["modelo"] = config.pop("model")
        # Caminhos do preset são relativos à raiz do checkout, independentemente do cwd.
        for key in ("data", "modelo"):
            if key in config:
                value = Path(config[key])
                if not value.is_absolute() and (key == "data" or value.parent != Path(".")):
                    value = RAIZ_PROJETO / value
                config[key] = value if key == "data" else str(value)
        # nargs='?' usa None para o positional ausente; mantenha o default configurado.
        parser.set_defaults(**config)
    args = parser.parse_args(argv)
    if args.data is None:
        parser.error("Informe o data.yaml como argumento ou na configuração --config.")
    if not args.data.is_file():
        parser.error(f"Dataset não encontrado: {args.data}")

    options = dict(
        data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device,
        project=str(RAIZ_PROJETO / "saidas" / "treinos"), name=args.name,
        workers=args.workers, freeze=args.freeze, patience=args.patience,
        seed=42, deterministic=True, optimizer="AdamW", lr0=0.001,
        amp=args.amp, close_mosaic=min(5, args.epochs),
    )
    if args.dry_run:
        print(json.dumps({"model": args.modelo, **options}, indent=2))
        return 0

    import torch

    if args.device is not None and str(args.device).lower() not in {"cpu", "mps"}:
        if not torch.cuda.is_available():
            parser.error("GPU CUDA solicitada, mas indisponível. Verifique a GPU NVIDIA, o driver e o PyTorch com CUDA.")
    torch.set_num_threads(args.threads)
    modelo = carregar_modelo(args.modelo)
    modelo.add_callback("on_pretrain_routine_start", lambda trainer: torch.set_num_threads(args.threads))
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
