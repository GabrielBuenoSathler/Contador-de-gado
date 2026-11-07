"""Detecção de gado em recortes SAHI na resolução original da imagem."""


def caixas_gado_sahi(predictions, shape):
    """Converte para xyxy/conf/classe, sem assumir cow=0 no modelo original."""
    import numpy as np

    height, width = shape[:2]
    rows = []
    for prediction in predictions:
        if prediction.category.name.lower() not in {"cow", "cattle"}:
            continue
        x1, y1, x2, y2 = prediction.bbox.to_xyxy()
        score = float(prediction.score.value)
        if not np.isfinite([x1, y1, x2, y2, score]).all():
            continue
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 > x1 and y2 > y1:
            rows.append([x1, y1, x2, y2, score, 0])
    return np.asarray(rows, dtype=np.float32).reshape(-1, 6)


class DetectorSAHI:
    def __init__(self, modelo, conf=0.1, imgsz=512, slice_size=512,
                 overlap=0.2, match_threshold=0.5, device="cuda:0"):
        from sahi import AutoDetectionModel

        if slice_size <= 0 or imgsz <= 0 or not 0 <= overlap < 1:
            raise ValueError("Tamanhos positivos; sobreposição em [0,1).")
        if not 0 <= conf <= 1 or not 0 < match_threshold <= 1:
            raise ValueError("Confiança em [0,1]; match_threshold em (0,1].")
        self.options = dict(slice_height=slice_size, slice_width=slice_size,
            overlap_height_ratio=overlap, overlap_width_ratio=overlap,
            perform_standard_pred=True, postprocess_type="GREEDYNMM",
            postprocess_match_metric="IOS", postprocess_match_threshold=match_threshold,
            postprocess_class_agnostic=False, verbose=0)
        self.model = AutoDetectionModel.from_pretrained(model_type="ultralytics",
            model_path=str(modelo), confidence_threshold=conf, image_size=imgsz, device=device)
        names = self.model.model.names.values()
        if not any(name.lower() in {"cow", "cattle"} for name in names):
            raise ValueError("O modelo não declara a classe cow/cattle.")

    def detectar(self, frame):
        import cv2
        from sahi.predict import get_sliced_prediction

        # OpenCV lê BGR; SAHI recebe RGB. Os recortes vêm do quadro original.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        prediction = get_sliced_prediction(rgb, self.model, **self.options)
        return caixas_gado_sahi(prediction.object_prediction_list, frame.shape)
