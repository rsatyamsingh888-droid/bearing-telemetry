import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from bearingtel.dataset import WindowDataset
from bearingtel.folds import GROUPS
from bearingtel.model import BearingCNN

FINAL = Path("runs/cnn/final")
FP32 = FINAL / "model.onnx"
PREP = FINAL / "model_prep.onnx"
INT8 = FINAL / "model_int8.onnx"
WINDOW_MS = 4096 / 42_000 * 1000


class Calibration(CalibrationDataReader):
    def __init__(self, ds, n=200):
        picks = np.random.default_rng(0).choice(len(ds), n, replace=False)
        self.items = [ds.x[i:i + 1].numpy() for i in picks]
        self.position = 0

    def get_next(self):
        if self.position >= len(self.items):
            return None
        item = {"window": self.items[self.position]}
        self.position += 1
        return item


def predict(session, x):
    scores = [session.run(None, {"window": x[i:i + 1]})[0] for i in range(len(x))]
    return np.concatenate(scores).argmax(axis=1)


def latency_ms(fn, runs=200):
    for _ in range(20):
        fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), float(np.percentile(times, 90))


def main():
    saved = np.load(FINAL / "norm.npz")
    norm = (saved["mean"], saved["std"])
    model = BearingCNN()
    model.load_state_dict(torch.load(FINAL / "model.pt"))
    model.eval()

    torch.onnx.export(model, (torch.zeros(1, 2, 4096),), str(FP32),
                      input_names=["window"], output_names=["scores"],
                      dynamo=True, external_data=False)

    dev = WindowDataset("dev", bearings=[b for g in GROUPS for b in g], norm=norm)
    quant_pre_process(str(FP32), str(PREP))
    quantize_static(str(PREP), str(INT8), Calibration(dev),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)

    test = WindowDataset("test", norm=norm)
    x, y = test.x.numpy(), test.y.numpy()
    torch.set_num_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1

    with torch.no_grad():
        pred_pt = model(test.x).argmax(dim=1).numpy()
        pt_med, pt_p90 = latency_ms(lambda: model(test.x[:1]))

    print(f"one window lasts {WINDOW_MS:.1f} ms; latency on 1 CPU thread\n")
    print(f"{'model':8s} {'size KB':>8s} {'test acc':>9s} {'agrees':>7s} {'median ms':>10s} {'p90 ms':>7s}")
    pt_size = (FINAL / "model.pt").stat().st_size / 1024
    print(f"{'pytorch':8s} {pt_size:8.1f} {np.mean(pred_pt == y):9.3f} {'-':>7s} {pt_med:10.2f} {pt_p90:7.2f}")

    for name, path in [("onnx", FP32), ("int8", INT8)]:
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        pred = predict(session, x)
        med, p90 = latency_ms(lambda: session.run(None, {"window": x[:1]}))
        size = path.stat().st_size / 1024
        print(f"{name:8s} {size:8.1f} {np.mean(pred == y):9.3f} {np.mean(pred == pred_pt):7.3f} "
              f"{med:10.2f} {p90:7.2f}")


if __name__ == "__main__":
    main()