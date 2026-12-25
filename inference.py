import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent))
from ultralytics import YOLO

lock = Lock()


def load_model(path: Path):
    if not path.is_file():
        return None
    # Ultralytics removes apostrophes from checkpoint paths.
    if "'" in str(path):
        with TemporaryDirectory() as folder:
            model = YOLO(shutil.copyfile(path, Path(folder) / "best.pt"))
    else:
        model = YOLO(path)
    if model.task != "classify" or len(model.names) != 985:
        raise ValueError("Expected a 985-class classifier")
    return model


def classify(model, image):
    # Adapted from predict_summary.py, single BGR image instead of directory.
    with lock:
        result = model.predict(image, imgsz=224, device="cpu", batch=1,
                               save=False, verbose=False)[0]
    probs = result.probs
    return [{"index": int(i), "label": result.names[i], "confidence": float(p)}
            for i, p in zip(probs.top5, probs.top5conf)]
