import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from main import app


class PredictTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("CURSIVE_IMAGE"), "Set CURSIVE_IMAGE for real inference")
    def test_cpu(self):
        path = Path(os.environ["CURSIVE_IMAGE"])
        with TestClient(app) as client:
            response = client.post("/predict", files={"file": ("sample.jpg", path.read_bytes())})
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            print(body)
            self.assertEqual(body["top1"], body["top5"][0])
            self.assertEqual(body["top1"]["label"], path.parent.name)
            direct = app.state.model.predict(str(path), imgsz=224, device="cpu",
                                             save=False, verbose=False)[0].probs
            self.assertEqual([p["index"] for p in body["top5"]], direct.top5)
            for p, score in zip(body["top5"], direct.top5conf):
                self.assertAlmostEqual(p["confidence"], float(score), places=5)

    def test_errors(self):
        import cv2
        import numpy as np
        image = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))[1].tobytes()
        with patch.dict(os.environ, CURSIVE_MODEL="missing-test.pt"), TestClient(app) as client:
            for data, status in [(b"bad", 400), (b"", 400), (b"x" * 8388609, 413),
                                 (image, 503)]:
                with self.subTest(status=status):
                    r = client.post("/predict", files={"file": ("sample.jpg", data, "image/jpeg")})
                    self.assertEqual(r.status_code, status)
            self.assertEqual(client.post("/predict").status_code, 422)

