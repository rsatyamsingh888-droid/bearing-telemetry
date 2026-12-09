import argparse
import time

import pandas as pd
import requests

WINDOW = 4096
FS = 42_000
URL = "http://127.0.0.1:8000/windows"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--machine", default="test-rig")
    args = parser.parse_args()

    df = pd.read_csv(args.file, usecols=["Accelerometer", "Acoustic"])
    period = WINDOW / FS
    print(f"streaming {args.file}: one windowevery {period * 1000:.0f} ms")

    for start in range(0, len(df) - WINDOW + 1, WINDOW):
        began = time.perf_counter()
        chunk = df.iloc[start:start + WINDOW]
        payload = {"machine": args.machine,
                   "accelerometer": chunk["Accelerometer"].tolist(),
                   "acoustic": chunk["Acoustic"].tolist()}

        response = requests.post(URL, json=payload, timeout=5)
        if not response.ok:
            print("service said:", response.status_code, response.text)
            response.raise_for_status()
        result = response.json()
        print(f"t={start / FS:5.2f} s  {result['prediction']:8s}  confidence {result['confidence']:.2f}")

        time.sleep(max(0.0, period - (time.perf_counter() - began)))



if __name__ == "__main__":
    main()