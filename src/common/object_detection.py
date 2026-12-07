class YoloDetector:
    """Optional frame detector. Downstream code decides how to use its boxes."""

    def __init__(self, weights):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))

    def detect(self, frames, *, device, confidence=0.25):
        results = self.model.predict(frames, conf=confidence, device=device, verbose=False)
        return [
            [{"label": result.names[int(label)], "score": float(score), "xyxy": box}
             for label, score, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                          result.boxes.xyxy.tolist(), strict=True)]
            for result in results
        ]
