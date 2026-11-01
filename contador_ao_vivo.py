#!/usr/bin/env python3
"""Entrada compatível; implementação em src/gado_identifier/visualizacao.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gado_identifier.visualizacao import main


if __name__ == "__main__":
    raise SystemExit(main())
