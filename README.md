# tigris-bench

Reproducible benchmarks for **TiGrIS**, a tiling ahead-of-time compiler plus INT8 runtime for
embedded devices, against **TFLite Micro** and, for RAM on STM32, **ST Edge AI Core**. Unless a
section says otherwise, every number below comes from a pinned on-device run recorded in this repo.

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
| Same person detector on a Raspberry Pi Pico 2 W (Cortex-M33, 150 MHz) | **OOM**, `ARENA_TOO_SMALL` | **runs**, 381 KB SRAM, 1.54 s | **runs**, 225 KB SRAM, 1.51 s |
| **ImageNet MobileNetV2** (alpha 0.35, 224x224, trained) | **OOM**, `ARENA_TOO_SMALL` | **runs**, 424 KB SRAM, 0.40 s | **runs**, 225 KB SRAM, 0.38 s |
| **MobileNetV2** (alpha 0.35, 224x224, untrained) | **OOM**, `ARENA_TOO_SMALL` | **runs**, 424 KB SRAM, 0.40 s | **runs**, 303 KB SRAM, 0.37 s |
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
NUCLEO-H753ZI with TiGrIS 0.15.0, so the TiGrIS figures differ slightly from the table; each page
plays back the board's serial output and lists the firmware hash:

- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_56ae7e9325b750ac2282d359)
  TFLite Micro: `AllocateTensors` fails, `ARENA_TOO_SMALL`
- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_b91a83d0da9b4080be23b379)
  TiGrIS: 374.62 ms median over 30 runs, 307023 B SRAM peak

### STM32: RAM on ST's own models

23 int8 networks from ST's model zoo, planned by ST Edge AI Core 4.1.0 with `--optimization ram` and
by TiGrIS 0.16.2. TiGrIS needs less RAM on all 23: 27 % less in the median, up to 81 %. The two
FdMobileNet 0.25 are about equal.

| Model | ST Edge AI Core, KiB | TiGrIS, KiB | Change | TiGrIS, streamed input, KiB |
|---|---|---|---|---|
| MobileNetV2 1.0, 224x224 | 1192.8 | **225.6** | -81.1 % | 179.5 |
| MobileNetV2 0.35, 224x224 | 686.5 | **169.0** | -75.4 % | 87.1 |
| MobileNetV2 0.35, 128x128 | 224.5 | **60.6** | -73.0 % | 32.5 |
| ST MNIST, 28x28 | 13.1 | **6.3** | -51.8 % | 6.3 |
| MobileNetV1 0.5, 224x224 | 397.7 | **196.5** | -50.6 % | 147.1 |
| MobileNetV1 0.25, 96x96, grayscale | 37.3 | **19.7** | -47.1 % | 19.5 |
| SqueezeNet 1.1, 224x224 | 756.2 | **427.7** | -43.4 % | 427.7 |
| SqueezeNet 1.1, 128x128 | 243.4 | **146.3** | -39.9 % | 146.3 |
| ResNet-8, 32x32 | 55.3 | **33.5** | -39.5 % | 32.2 |
| ResNet-32, 32x32 | 55.3 | **35.2** | -36.3 % | no gain |
| ST EfficientNet LC, 224x224 | 298.2 | **210.5** | -29.4 % | 209.6 |
| ST EfficientNet LC, 128x128 | 98.5 | **72.1** | -26.8 % | 71.7 |
| ST YOLO LC, 256x256 | 264.1 | **206.4** | -21.9 % | 101.5 |
| ST YOLO LC, 224x224 | 203.8 | **159.8** | -21.6 % | 82.1 |
| ST YOLO LC, 192x192 | 151.5 | **119.1** | -21.4 % | 64.7 |
| MobileNetV1 0.25, 224x224 | 198.8 | **156.8** | -21.1 % | 73.6 |
| ST FdMobileNet, 224x224 | 199.8 | **158.5** | -20.7 % | 64.3 |
| ST FdMobileNet, 128x128 | 66.7 | **54.6** | -18.1 % | 24.8 |
| MobileNetV1 0.25, 96x96 | 37.3 | **31.2** | -16.3 % | 19.6 |
| Tiny YOLOv2, 416x416 | 713.0 | **603.0** | -15.4 % | 432.6 |
| Tiny YOLOv2, 224x224 | 217.8 | **199.0** | -8.6 % | 149.4 |
| FdMobileNet 0.25, 128x128 | 49.1 | **48.6** | -1.0 % | 12.5 |
| FdMobileNet 0.25, 224x224 | 148.5 | **148.0** | -0.3 % | 32.3 |

MobileNetV2 0.35 at 224x224 shows what that buys. ST's plan holds one tensor of 588 KiB, and the
largest SRAM block of a NUCLEO-H753ZI is 512 KiB. TiGrIS runs the same file there in 169 KiB, or in
87 KiB when a camera or decoder hands over the image row by row.

20 of the 23 ran on that board with outputs identical to TFLite Micro's reference kernels. The other
three need more flash than it has and ran as the same Cortex-M7 code in emulation, also with
identical outputs. ST's closed library is the faster one on this board. TiGrIS runs on open kernels
and beyond ST's chips: 11 of these networks also ran on an ESP32-S3 from the same plan files.

Every figure is activations, input and output buffers and kernel scratch (CMSIS-NN for TiGrIS). It
leaves out the bookkeeping of the two runtimes, at most 4 KiB for TiGrIS; with it counted on both
sides, TiGrIS stays below on all 23. The TiGrIS column uses `--allow-input-overwrite`. The last
column adds `--stream-input` and leaves out the buffer of the row source. Model files and budgets are in
[`cortex-m/st-edge-ai-memory.csv`](cortex-m/st-edge-ai-memory.csv):

```bash
pip install tigris-ml==0.16.2
tigris compile mobilenet_v2_0.35_224_fft_int8.tflite -m 21504 -m 153424 --allow-input-overwrite
stedgeai analyze --model mobilenet_v2_0.35_224_fft_int8.tflite --target stm32h7 --optimization ram
```

`compile` prints the total without kernel scratch. An app from `tigris codegen --backend cmsis-nn`,
built with `-DTIGRIS_CMSIS_NN_SCRATCH_BYTES=0u`, prints the fast arena the plan needs with it.

### ESP32-S3: latency (how fast, with acceleration?)

ESP32-S3, INT8. TiGrIS dispatches to ESP-NN; TFLM uses its optimized kernels.

| Model | TFLite Micro | TiGrIS (ESP-NN) | TiGrIS (portable ref) |
|---|---|---|---|
| DS-CNN | 22.7 ms | **17.1 ms** | 188 ms |

The ESP-NN path is **11x faster** than TiGrIS's own portable reference kernel, and 1.32x faster
than TFLM on DS-CNN.

The three DS-CNN cells, recorded on an ESP32-S3 with TiGrIS 0.15.4 and the suite's earlier cache
settings, so the times differ from the table; each page plays back the board's serial output and
lists the firmware hash:

- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_ed72e50dd34627e4a36b1d38)
  TFLite Micro: 23.31 ms mean over 10 runs
- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_dbf29a63ee68721892daa2ae)
  TiGrIS (ESP-NN): 20.08 ms mean over 10 runs
- [![Run on SiliconRig](https://siliconrig.dev/badge/run-on-siliconrig.svg)](https://siliconrig.dev/record/rec_7704da2896a5763650c9553d)
  TiGrIS (portable reference): 535.08 ms mean over 10 runs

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
