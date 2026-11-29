#!/usr/bin/env python3
"""Fetch the Wake Vision person detector for the Cortex-M deployability benchmark.

Wake Vision's reference MobileNetV2 with width multiplier 0.25 at 224x224, trained
on the Wake Vision dataset: a person / no-person INT8 classifier with uint8 input
and uint8 output, 420,400 B, Apache-2.0. TFLite Micro needs a 1.16 MiB arena for
it, more than the SRAM of the H753 or the RP2350; TiGrIS tiles it at a 32 KiB
fast budget.

The file is pinned to a commit of the Wake Vision repository and checked by
SHA-256.

Usage: python prepare_wv_mbv2.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
sys.path.insert(0, str(HERE))
from prepare import generate_c_header  # noqa: E402

URL = ("https://raw.githubusercontent.com/harvard-edge/Wake_Vision/"
       "241fca74e10f5c71a18faed7821d81eb16601654/model_zoo/"
       "wv_quality_mobilenetv2.tflite")
SHA256 = "865e1b04e0c8fadb7c2f21cf6911fb100467aac638f0b4815008ff84c41d6bd1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tflite = OUT / "wv_mbv2_a25_r224_i8.tflite"
    if not tflite.is_file() or hashlib.sha256(tflite.read_bytes()).hexdigest() != SHA256:
        print(f"Fetching {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != SHA256:
            raise SystemExit(f"SHA-256 mismatch: got {digest}, expected {SHA256}")
        tflite.write_bytes(data)
    generate_c_header(tflite, OUT / "wv_mbv2_tflite_i8.h", "wv_mbv2_tflite_i8")
    print(f"Wrote {tflite.name} and wv_mbv2_tflite_i8.h")


if __name__ == "__main__":
    main()
