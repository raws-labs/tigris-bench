# tigris-bench

Reproducible benchmarks for **TiGrIS**, a tiling ahead-of-time compiler plus INT8 runtime for
embedded devices, with **TFLite Micro** as the baseline. Unless a section says otherwise, every
number below comes from a pinned on-device run recorded in this repo.

> Looking for the *story* behind the numbers? Read the [TiGrIS blog and docs](https://tigris-ml.dev).
> This repo is the reproducible evidence; the site is the narrative.

## Headline results

### Cortex-M: deployability (does it fit and run?)

NUCLEO-H753ZI (Cortex-M7, on-chip SRAM only) unless the row names another board, INT8, CMSIS-NN.
Same weights in every column: TiGrIS compiles its plan from the TFLite file TFLM runs. SRAM is the measured peak from
`cortex-m/deployability-hil/results/summary.json`, in KB of 1000 bytes.

| Model | TFLite Micro | TFLite Micro after `tigris export` | TiGrIS runtime |
|---|---|---|---|
| **Wake Vision person detection** (MobileNetV2 alpha 0.25, 224x224, trained) | **OOM**, `ARENA_TOO_SMALL` | **runs**, 381 KB SRAM, 0.32 s | **runs**, 225 KB SRAM, 0.30 s |
| Same person detector on a Raspberry Pi Pico 2 W (Cortex-M33, 150 MHz) | **OOM**, `ARENA_TOO_SMALL` | **runs**, 381 KB SRAM, 1.54 s | **runs**, 225 KB SRAM, 1.52 s |
| **ImageNet MobileNetV2** (alpha 0.35, 224x224, trained) | **OOM**, `ARENA_TOO_SMALL` | **runs**, 424 KB SRAM, 0.40 s | **runs**, 225 KB SRAM, 0.38 s |
| **MobileNetV2** (alpha 0.35, 224x224, untrained) | **OOM**, `ARENA_TOO_SMALL` | **runs**, 423 KB SRAM, 0.40 s | **runs**, 303 KB SRAM, 0.37 s |
| DS-CNN (keyword spotting) | 22.7 KB SRAM, 12.8 ms | | 16.4 KB, 11.1 ms |
| Anomaly detection | 15.8 KB SRAM, 1.2 ms | | 1.0 KB, 1.2 ms |
| Time-series forecast | 3.0 KB SRAM, 0.3 ms | | 1.5 KB, 0.3 ms |

TFLM's single contiguous arena cannot hold any of the three MobileNetV2 models, so stock TFLM
fails `AllocateTensors`. `tigris export` rewrites the same TFLite file in row bands, and stock
TFLM then runs each of them on the H753 with output identical to TiGrIS. The TiGrIS runtime
tiles further, so the same models run in 28 to 47 percent less SRAM; that count includes the
slow-pool spill, which on the H753 sits in the same on-chip SRAM. For the three small models
export finds no smaller arena and writes an unchanged copy, so they have no export cell.

The untrained MobileNetV2 cells for stock TFLM and the TiGrIS runtime, recorded on a
NUCLEO-H753ZI in runs separate from the table; each page plays back the board's serial output and
lists the firmware hash:

- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_56ae7e9325b750ac2282d359)
  TFLite Micro: `AllocateTensors` fails, `ARENA_TOO_SMALL`
- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_2f13317d1aa1bad05f6f5250)
  TiGrIS 0.17.0: 372.11 ms median over 30 runs, 302979 B SRAM peak

### ESP32-S3: latency (how fast, with acceleration?)

ESP32-S3, INT8. TFLM and the TiGrIS (ESP-NN) column run the ESP-NN 1.6.0 kernels.
Both firmwares read their weights from flash over four data lines (QIO).

| Model | TFLite Micro | TiGrIS (ESP-NN) | TiGrIS (portable ref) |
|---|---|---|---|
| DS-CNN | 14.2 ms | 8.0 ms | 188 ms |

The ESP-NN path is **23x faster** than TiGrIS's own portable reference kernel.

The three DS-CNN cells, recorded on an ESP32-S3 in runs separate from the table and with two-line
flash; each page plays back the board's serial output and lists the firmware hash:

- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_9eedf4e92627762abd4d9cf8)
  TFLite Micro: 14.35 ms mean over 10 runs
- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_acfe4e7ee754bf5a1772716a)
  TiGrIS 0.17.0 (ESP-NN): 8.62 ms mean over 10 runs
- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_41c0f9cf0bfc14fde9136ff3)
  TiGrIS 0.17.0 (portable reference): 188.18 ms mean over 10 runs

### Emulated Cortex-M55: capability (functional)

Larger models on an emulated Arm Cortex-M55 (QEMU Corstone-300). QEMU is functional, **not
cycle-accurate**, so these are correctness + memory-fit results, not latency.

| Model | Result |
|---|---|
| ResNet-50 (25 M params) | runs, 508 KB fast-SRAM working set, bit-exact vs host |

## Reproduce

Each target is a self-contained "clone, build, flash, same numbers" unit:

| Path | Target | How |
|---|---|---|
| [`cortex-m/deployability-hil/`](cortex-m/deployability-hil) | H753, F446, RP2350 | real hardware (SiliconRig HIL) |
| [`esp32s3/latency-hil/`](esp32s3/latency-hil) | ESP32-S3 | real hardware (SiliconRig HIL) |
| [`cortex-m/m55-qemu/`](cortex-m/m55-qemu) | emulated Cortex-M55 | QEMU, no hardware needed |

Models are prepared once in [`models/`](models) and shared by every target. Compiler/runtime
releases are pinned per suite in `core-versions.json`, fetched and enforced by the tooling in `common/`.

## Methodology

- **Weight-matched.** TiGrIS compiles the same TFLite file TFLM runs, so both sides execute the
  *identical* INT8 weights and every cell is apples-to-apples.
- **Honest RAM.** SRAM figures are the measured working set, not a provisioned arena.
- **Provenance.** Every result carries the compiler/runtime commit and plan schema, validated in CI.

## Layout

```
cortex-m/
  deployability-hil/   # H753/F446/RP2350 on real hardware
  m55-qemu/            # emulated Cortex-M55
esp32s3/
  latency-hil/         # ESP32-S3 on real hardware
models/                # shared model prep (one source of truth)
common/                # version + provenance tooling
core-versions.json     # per-suite TiGrIS release pins
```
