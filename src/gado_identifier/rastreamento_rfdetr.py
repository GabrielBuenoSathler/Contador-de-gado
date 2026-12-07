"""Adapta caixas RF-DETR ao BoT-SORT e à contagem acumulada do projeto."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import time

from .contador import ContagemVideo


@dataclass
class CaixaRastreada:
    xyxy: list[float]
    conf: float
    id: int | None


def associar_ids(caixas, tracks, conf):
    """O último campo do BoT-SORT aponta à detecção de entrada, mesmo reordenada."""
    ids = {int(row[-1]): int(row[4]) for row in tracks if int(row[4]) >= 0}
    return [CaixaRastreada(list(box), float(score), ids.get(i))
            for i, (box, score) in enumerate(caixas) if score >= conf]


def configurar_reid(options, config, reid=None, reid_model=None,
                    appearance_thresh=None, proximity_thresh=None):
    """RF-DETR precisa de encoder externo; model:auto requer features do YOLO."""
    options = dict(options)
    if reid_model is not None:
        if reid is False:
            raise ValueError("--no-reid não pode ser combinado com --reid-model.")
        options.update(with_reid=True, model=str(reid_model))
    if reid is not None:
        options["with_reid"] = reid
    for name, value in (("appearance_thresh", appearance_thresh), ("proximity_thresh", proximity_thresh)):
        if value is not None:
            if not 0 <= value <= 1:
                raise ValueError(f"{name} deve estar em [0,1].")
            options[name] = value
    if options.get("with_reid"):
        name = str(options.get("model") or "").strip()
        if name in ("", "auto"):
            raise ValueError("RF-DETR com ReID exige um modelo externo explícito; model:auto não é compatível.")
        model = Path(name)
        # Caminhos no YAML são relativos à pasta do preset. Nomes oficiais sem
        # diretório continuam disponíveis para download pelo Ultralytics.
        if not model.is_absolute() and model.parent != Path("."):
            model = (Path.cwd() / model if reid_model is not None else config.parent / model).resolve()
        options["model"] = str(model)
        options["device"] = "cuda"
    return options


class EncoderAuditado:
    """Registra extração real de embeddings sem modificar suas saídas."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.stats = dict(chamadas=0, recortes=0, embeddings_validos=0, dimensao=None, tempo_ms=0.0)

    def __call__(self, image, boxes):
        start = time.perf_counter()
        features = self.encoder(image, boxes)
        if len(features) != len(boxes):
            raise ValueError("Encoder ReID retornou quantidade de embeddings divergente das caixas.")
        self.stats["chamadas"] += 1
        self.stats["recortes"] += len(boxes)
        self.stats["tempo_ms"] += (time.perf_counter() - start) * 1000
        for feature in features:
            if feature is not None:
                self.stats["embeddings_validos"] += 1
                self.stats["dimensao"] = len(feature)
        return features


class RastreamentoRFDETR:
    def __init__(self, config: Path, conf=0.25, min_frames=15, fps=30,
                 new_track_thresh=None, nms_iou=0.6, reid=None, reid_model=None,
                 appearance_thresh=None, proximity_thresh=None):
        import yaml
        from ultralytics.trackers.bot_sort import BOTSORT

        if min_frames < 1:
            raise ValueError("min_frames deve ser positivo")
        if not 0 <= conf <= 1 or not 0 < nms_iou <= 1:
            raise ValueError("Confiança em [0,1] e nms_iou em (0,1].")
        options = yaml.safe_load(config.read_text(encoding="utf-8"))
        options = configurar_reid(options, config, reid, reid_model,
                                  appearance_thresh, proximity_thresh)
        if new_track_thresh is not None:
            if not 0 <= new_track_thresh <= 1:
                raise ValueError("Confiança para novo ID deve estar em [0,1].")
            options["new_track_thresh"] = new_track_thresh
        # Preserva a duração em segundos do buffer configurado em unidades de 30 FPS.
        options["track_buffer"] = max(1, round(options["track_buffer"] * fps / 30))
        self.tracker = BOTSORT(SimpleNamespace(**options))
        self.encoder_auditado = None
        if options.get("with_reid"):
            if self.tracker.encoder is None:
                raise RuntimeError("ReID solicitado, mas o tracker não carregou um encoder.")
            self.encoder_auditado = EncoderAuditado(self.tracker.encoder)
            self.tracker.encoder = self.encoder_auditado
        self.low_conf = options["track_low_thresh"]
        self.conf = conf
        self.min_frames = min_frames
        self.nms_iou = nms_iou
        self.options = options
        self.contagem = ContagemVideo()
        self.quadro = 0
        self.historico = {}
        self.sem_id = 0

    def atualizar(self, detections, frame, *, classe=0):
        import numpy as np
        from ultralytics.engine.results import Boxes

        selected = detections[(detections.class_id == classe) & (detections.confidence >= self.low_conf)]
        if self.nms_iou < 1:
            selected = selected.with_nms(threshold=self.nms_iou)
        data = np.column_stack((selected.xyxy, selected.confidence, selected.class_id)).astype(np.float32)
        tracks = self.tracker.update(Boxes(data, frame.shape[:2]), img=frame)
        caixas = associar_ids(list(zip(selected.xyxy, selected.confidence)), tracks, self.conf)
        self.contagem.atualizar(caixas)
        self.quadro += 1
        for caixa in caixas:
            if caixa.id is None:
                self.sem_id += 1
                continue
            info = self.historico.setdefault(caixa.id, dict(primeiro_quadro=self.quadro,
                ultimo_quadro=self.quadro, reaparecimentos=0, maior_intervalo=0))
            intervalo = self.quadro - info["ultimo_quadro"] - 1
            if intervalo > 0:
                info["reaparecimentos"] += 1
                info["maior_intervalo"] = max(info["maior_intervalo"], intervalo)
            info["ultimo_quadro"] = self.quadro
        return caixas

    def diagnostico(self):
        return dict(ids_criados=len(self.contagem.frames_por_id),
                    ids_confirmados=self.unicos,
                    ids_descartados=sum(n < self.min_frames for n in self.contagem.frames_por_id.values()),
                    observacoes_sem_id=self.sem_id, historico=self.historico,
                    reid=self.encoder_auditado.stats if self.encoder_auditado else None)

    @property
    def unicos(self):
        return self.contagem.distintos(self.min_frames)
