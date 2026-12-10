# bearing-telemetry

bearing fault diagnosis from vibration and acoustic telemetry, trained
from scratch on piblic data and evaluated on bearingss the model has 
never seen.

**Status: complete (v1.0).**

- **Model:** 1D CNN with 22,693 parameters, trained from scratch on 20 bearings
  (University of Ottawa dataset, CC BY 4.0).
- **Honest evaluation:** split by bearing. Test accuracy **0.559** on 4 unseen
  bearings; a random split of windows would have reported **1.000**.
- **As a damage alarm** on the test bearings: 63 % of damaged windows detected,
  **no false alarms**.
- **Data problems found and fixed:** session-dependent sensor offsets that
  revealed the fault class without any vibration information.
- **Telemetry pipeline:** real-time sensor stream → FastAPI service →
  debounced alarm → live dashboard.
- **Edge:** int8 model of **52 KB**, **0.05 ms** per 97.5 ms window on one CPU thread.

## Data

University of Ottawa Rolling-element Dataset (UORED-VAFCLS, vs):
20 bearings, each recorded healthy, with a developing fault and with a
fault (inner race, outer race, ball or cage; 5 bearings each).
42 kHz, 10 s per recording. Licence: CC BY 4.0, see
[DATA_LICENSE.md](DATA_LICENSE.md).

## Findings from exploring the data

- Speed (1819 rpm) and load are stored once per recording, not as signals.
The temperature channel behaves like noise and is not used.
- Damage raised vibration in 19 of 20 bearings, but the developing stage
was louder than the faulty stage in 8 of 20. Vibration level shows
that something changed, not how far the damage has progeressed.
- Healthy bearings differ in vibration level by a factor of about 15, so
no fixed threshold seperates healthy from damaged across bearings.
([docs/survey.md](docs/survey.md))
- Recordings carry constant offsets of up to 178 units that depend on the
recording session. All inner-race fault recordings sit near 50 while
most healthy recordings sit near 1, so the offset alone would reveal
the class. A piezoelectric accelerometer cannot measure a constant, so
each window's mean is removed before training.
- Inner-race damage on bearing 1 produces impact bursts about 33 ms apart, once per shaft revolution at 1819 rpm.
([docs/bearing1_signals.png](docs/bearing1_signals.png))
- Random gain augmentation (×¼ to ×4) fixed loudness-driven error on bearings 2 and 8 but hurt cage detection; mean cross-validated accuracy 0.795 vs 0.782 without, within ±0.10 spread between folds. Not adopted.

## Method

- Windows of 4,096 samples (about 0.1 s, three shaft revolutions).
- 5 classes: healthy, inner race, outer race, ball, cage.
- Split by bearing: per fault type, 3 bearings for training, 1 for
  validation, 1 for testing. A bearing's healthy, developing and faulty
  recording always stay in the same set.


## Results

All numbers are produced by the scripts in this repository.
Model: 1D CNN, 22,693 parameters, trained from scratch.

| Evaluation | Accuracy |
|---|---|
| Random split of windows, same bearings in train and validation | 1.000 |
| 4-fold cross-validation by bearing (16 bearings) | 0.78 ± 0.10 |
| **Test: 4 bearings never used for training or model choice** | **0.599** |

The random split lets windows from the same recording appear in both training and validation, so the model only has to recognise recording it has already heard. Splitting by bearing measures what matters in practice: diagnosing a bearing the model has never seen. The differemce , 44 points, is how much a random split would have overstated the result.

on the test bearings, as a damage alarm (any fault class counts):

| | Rate |
|---|---|
| Damaged windows detected | 0.63 |
| ↳ developing faults | 0.53 |
| ↳ full faults | 0.75 |
| False alarm on the healthy windows | 0.00 |

Full output: [docs/test_result.txt](docs/text_results.txt).

## Limitations

- **Few bearings.** Training uses 4 bearings per fault type. The model learns how damage looked on those bearings rather than in general;
results vary by ±10 points depending on which bearings are held out.
- **The test result rests on 12 recordings,** so each one moves accuracy by about 8 points.
-**Cross-validation figure are optimistic,** as each fold reports its best epoch on its own validation bearings.
- **one test rig, one speed and load.** Nothing here show how the model behaves on other machines or operating conditions. 


## Telemetry pipeline

| Healthy bearing | Developing fault |
|---|---|
| ![Dashboard, healthy: no alarm](docs/dashboard_ok.png) | ![Dashboard, inner-race fault developing: alarm](docs/dashboard.png) |

The dashboard (served at `/`) polls `/status` every 0.5 s and shows the
alarm state, the latest vibration window, and the predictions of the last
100 windows. Shown: test bearing 5's healthy, developing and faulty
recordings played back to back. The recordings were made separately; they
are joined here to demonstrate the pipeline on a real degradation sequence.

```
sensor simulator  ->  FastAPI service  ->  GET /status
```

- `scripts/stream_sensor.py` replays a recording in real time, one window
  (4,096 samples, 97.5 ms) at a time, like a sensor on the machine.
- `bearingtel/service.py` receives each window at `POST /windows`, applies
  exactly the preprocessing used in training, classifies it, and keeps the
  last 100 results.
- `GET /status` raises an alarm only when at least 7 of the last 10 windows
  (about one second) show damage, so single misclassified windows do not
  trigger it.

```bash
uvicorn bearingtel.service:app                              # terminal 1
python scripts/stream_sensor.py --file data/raw/I_5_2.csv  # terminal 2
```

## Edge deployment

`scripts/edge_export.py` exports the final model to ONNX, applies static
int8 quantization (QDQ, per-channel, calibrated on 200 training windows) and
measures it on the test set. Latency: median of 200 runs on one CPU thread
of an Apple M-series laptop.

| Model | Size | Test accuracy | Same prediction as PyTorch | Time per window |
|---|---|---|---|---|
| PyTorch | 97 KB | 0.559 | – | 0.17 ms |
| ONNX fp32 | 115 KB | 0.559 | 100 % | 0.11 ms |
| ONNX int8 | 52 KB | 0.565 | 99.0 % | 0.05 ms |

One window covers 97.5 ms, so the int8 model needs about 0.05 % of one
core to keep up in real time. Quantization changed 1 % of predictions; the
accuracy difference is within noise. The int8 file is 2.2× smaller rather
than 4×, because fixed graph and quantization overhead is a large share of
such a small model. At 52 KB it would fit in the flash memory of typical
industrial microcontrollers; running it on one was not tested.


## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .

# Download the dataset ("Download All") as described in DATA_LICENSE.md, then:
python scripts/prepare_data.py <path to the zip or unzipped folder>
python scripts/survey.py                                   # docs/survey.md
python scripts/make_windows.py                             # windows, split by bearing
for f in 0 1 2 3; do python scripts/train.py --fold $f; done   # cross-validation
python scripts/train_final.py --epochs 9                   # final model
python scripts/evaluate.py --test                          # test results
python scripts/random_split.py                             # random-split comparison
python scripts/edge_export.py                              # ONNX, int8, latency
```

Trained models are attached to the [v1.0 release](../../releases). To run the
service without training, place `model.pt` and `norm.npz` in `runs/cnn/final/`.

## Licence

Code: MIT. Data and the models trained on it: CC BY 4.0, credit to Sehri and
Dumond, University of Ottawa; see [DATA_LICENSE.md](DATA_LICENSE.md).