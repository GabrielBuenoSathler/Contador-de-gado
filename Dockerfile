FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/workspace/saidas/config/matplotlib \
    YOLO_CONFIG_DIR=/workspace/saidas/config/ultralytics

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt pyproject.toml README.md ./
RUN pip install --upgrade pip setuptools \
    && pip install -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY contador_gado.py contador_ao_vivo.py ./
RUN pip install -e .

RUN mkdir -p /workspace/dados /workspace/modelos /workspace/saidas \
    /workspace/saidas/config/matplotlib /workspace/saidas/config/ultralytics

CMD ["python", "-m", "gado_identifier.cli", "--help"]
