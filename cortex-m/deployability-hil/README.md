# Cortex-M Deployability Benchmark: TiGrIS vs TFLite Micro

Measures inference latency, activation-memory working set, and bit-exact
device-to-device output parity for the TiGrIS runtime against TFLite Micro on
three Cortex-M architectures, on INT8 models. Sibling to `../../esp32s3/latency-hil/` (the
same comparison on ESP32-S3). Build and run: see `BUILD.md`.

## Boards

| Board | Chip | Core | Clock | Flash | RAM |
|---|---|---|---|---|---|
| NUCLEO-H753ZI | STM32H753ZI | Cortex-M7 | 480 MHz | 2 MB | 1056 KB in 5 regions, largest 512 KB (AXI SRAM) |
| NUCLEO-F446RE | STM32F446RE | Cortex-M4F | 180 MHz | 512 KB | 128 KB |
| Raspberry Pi Pico 2 W | RP2350 | dual Cortex-M33 | 150 MHz | 4 MB (ext QSPI) | 520 KB |

RAM sizes are the linker memory regions. The H753 regions are AXI SRAM 512 KB,
SRAM D2 288 KB, SRAM D3 64 KB, DTCM 128 KB and ITCM 64 KB. Its linker script
places `.data`, `.bss` and the heap in the AXI SRAM and the stack in DTCM. Every
arena is `.bss`, so both the TFLM tensor arena and the TiGrIS arenas must fit in
the one 512 KB AXI SRAM. KB and MB in this README are 1024 B and 1024 KB.

## Method

TiGrIS and TFLite Micro run the same INT8 models: TiGrIS compiles its plan from
the `.tflite` file TFLM embeds, and both link the same pinned CMSIS-NN commit.
The comparison is TiGrIS vs TFLM, both on cmsis_nn, device-to-device. The x86
host tflite interpreter rounds gemmlowp ties differently from on-device
CMSIS-NN, so it is not used as a baseline. All boards build at `-O2`; each runs
at its rated clock, verified per run by a clock guard in `results.py`. Latency
is the median of 30 runs (DWT cycle counter on M7/M4, hardware `time_us` on
M33). RAM is the activation working set: TiGrIS `sram_peak` (fast-arena peak +
slow-pool spill + scratch + tensor table + executor workspace) against TFLM
`arena_used`; weights live in flash and are excluded, as is stack. Captured
remotely on a SiliconRig hardware-in-the-loop lab via `scripts/run_all.sh`.

For each TiGrIS cell, CMake runs `tigris codegen <plan> --backend
{cmsis-nn|reference} --format core`. The generated, backend-specific deployment
core loads the embedded plan, resets runtime memory, prepares the backend, and
selects/executes its dispatcher. Codegen also writes the plan's kernel
selection, and the runtime is built with it, so the firmware links only the
kernels the plan uses, as TFLM's op resolver does on its side. The benchmark
harness supplies only the board entry point, statically sized arenas, benchmark
input pattern, timing, and machine-parseable reporting.

Every cell times its runs on a constant input (every int8 value 1), which is
also the input the reported RAM comes from. After the result line it runs 8
more inferences on pseudo-random int8 inputs (xorshift32 from a fixed seed,
`harness/parity_input.h`); the TiGrIS and TFLM harnesses generate the same
bytes, and the parity gate compares the outputs for all 9 inputs.

Three INT8 models are used: DS-CNN (keyword spotting, conv/depthwise, ~23K
params / 24 KB weights), an anomaly-detection dense autoencoder (~266K params /
265 KB weights, 10 FC layers), and a 1D-signal timeseries CNN (3 strided convs +
global-average + Dense, ~5.4K params / 5.5 KB weights). Parameter counts are
int8 weights plus biases, measured from the committed plans.

## NUCLEO-H753ZI (Cortex-M7 @ 480 MHz)

**DS-CNN:**

| Framework | Kernel | Latency | Cycles | RAM (work. set) | Flash (firmware) |
|---|---|---|---|---|---|
| TiGrIS | cmsis_nn | 11.13 ms | 5.34 M | 16.0 KB | 163 KB |
| TFLM | cmsis_nn | 12.84 ms | 6.16 M | 22.2 KB | 187 KB |
| TiGrIS | s8_ref | 43.63 ms | 20.94 M | 15.9 KB | 134 KB |

**Anomaly detection:**

| Framework | Kernel | Latency | Cycles | RAM (work. set) | Flash (firmware) |
|---|---|---|---|---|---|
| TiGrIS | cmsis_nn | 1.22 ms | 584 K | 0.9 KB | 391 KB |
| TFLM | cmsis_nn | 1.16 ms | 559 K | 15.5 KB | 428 KB |
| TiGrIS | s8_ref | 2.73 ms | 1.31 M | 0.9 KB | 377 KB |

**Timeseries:**

| Framework | Kernel | Latency | Cycles | RAM (work. set) | Flash (firmware) |
|---|---|---|---|---|---|
| TiGrIS | cmsis_nn | 0.322 ms | 155 K | 1.5 KB | 135 KB |
| TFLM | cmsis_nn | 0.347 ms | 167 K | 2.9 KB | 156 KB |
| TiGrIS | s8_ref | 0.925 ms | 444 K | 1.1 KB | 112 KB |

- Output is bit-exact device-to-device: every (model, framework, kernel) cell
  emits the identical INT8 vector (max abs diff 0) on the constant input and on
  each of the 8 seeded inputs, checked by `scripts/validate_accuracy.py`.
- CMSIS-NN vs the portable reference kernels (same model, both `-O2`): 3.9x
  (DS-CNN) / 2.2x (AD) / 2.9x (TS) on the M7.
- Cycles are clock-independent; ms is at 480 MHz.
- Latency, cycles, RAM, and firmware sizes come from the same tracked,
  provenance-bearing run in `results/summary.json`.

## NUCLEO-F446RE (Cortex-M4F @ 180 MHz)

| Model | TiGrIS cmsis | TFLM cmsis | TiGrIS s8 | RAM (TiGrIS / TFLM) |
|---|---|---|---|---|
| TS | 1.62 ms | 1.81 ms | 5.49 ms | 1.5 / 2.9 KB |
| AD | 5.04 ms | 4.82 ms | 14.95 ms | 0.9 / 15.5 KB |
| DS-CNN | 63.71 ms | 69.08 ms | 271.52 ms | 16.0 / 22.2 KB |

Output is byte-identical to the H753 (same weights, two architectures). The
128 KB SRAM holds every model.

## Raspberry Pi Pico 2 W / RP2350 (Cortex-M33 @ 150 MHz)

A separate pico-sdk build (UF2 flash, `time_us` timing), same runtime and
compiler. The suite tracks TFLM on this board only for the MobileNetV2 models
below, so this table has no TFLM column. Output is byte-identical to the H753
and F446. Weights are read from QSPI flash via XIP.

| Model | TiGrIS cmsis | TiGrIS s8 | RAM |
|---|---|---|---|
| TS | 2.82 ms | 6.06 ms | 1.5 KB |
| AD | 35.53 ms | 28.79 ms | 0.9 KB |
| DS-CNN | 63.63 ms | 250.37 ms | 16.0 KB |

The FC-heavy AD is slower here (35.53 ms vs 5.04 ms on the F446): each of its
265 KB of weights is read once per inference from XIP flash with no reuse, so it
is QSPI-bandwidth-bound. The conv models reuse weights across spatial positions
and stay fast.

## MobileNetV2 (tiling)

MobileNetV2 (alpha 0.35, 224x224, INT8, 413 KB weights, 52 convs with
inverted-residual ADD skips) has a naive activation peak of 735 KB, larger than
the largest contiguous SRAM of any of these boards. TiGrIS tiles it to a
295.9 KB working set (122.5 KB fast + 171.5 KB slow-pool spill + 1.9 KB
scratch/runtime metadata; 19 of its 21 stages tiled, all of them in chains), with
bit-exact output across boards.

| Board (SRAM) | TiGrIS (tiled) | TFLM (no tiling) |
|---|---|---|
| H753ZI (512 KB) | runs, 0.37 s, 295.9 KB | OOM at AllocateTensors |
| RP2350 (520 KB) | runs, 1.83 s, 295.9 KB | OOM at AllocateTensors |
| F446RE (128 KB) | does not fit | does not fit |

- On the H753, TFLM given a 480 KB arena (491,520 B of the 512 KB AXI SRAM)
  fails `AllocateTensors` with `ARENA_TOO_SMALL`. Its activation plan alone
  needs at least 735 KB (752,640 B): the 1x1 expansion CONV_2D of the first
  stride-2 block writes a 112x112x48 tensor (588 KB) that is still live while
  the next operator, a stride-2 DEPTHWISE_CONV_2D, writes its 56x56x48 output
  (147 KB). TFLM adds its persistent allocations on top. The device log states
  no required size: the harness registers no TFLM debug-log callback, so the
  allocator's message is dropped. TiGrIS runs the identical model on the same
  board.
- Rewritten by `tigris export`, the same model runs on stock TFLM on the H753
  and the RP2350: `arena_used` is 413.8 KB on both, and the output is identical
  to TiGrIS (`h753_mbv2_tflm_export`, `rp2350_mbv2_tflm_export`). Export finds
  no rewrite that lowers the arena of the other three models.
- Compiled at a 48 KB fast budget (`h753_mbv2_48k_cmsis_nn`), the same model
  runs on the H753 in 219.3 KB at 0.37 s, with output identical to the 128 KB
  plan.
- The F446 cannot hold MobileNetV2: the firmware with its 476 KB plan exceeds
  the 512 KB flash, and the 296 KB tiled working set exceeds its 128 KB SRAM.
- RP2350 is ~4.9x slower than the H753 on this model (XIP-bound: 413 KB of
  weights streamed from QSPI flash each inference, plus the lower clock).

## Trained MobileNetV2 (ImageNet)

The same architecture with trained weights: the ImageNet MobileNetV2 (alpha
0.35, 224x224, INT8, 1000 classes) from STMicroelectronics' STM32 model zoo,
with a uint8 input and a float32 softmax output. Its 1654 KB of weights and
biases are mostly the 1000-class classifier; its naive activation peak is the
same 735 KB. TiGrIS tiles it to a 219.4 KB working set (45.9 KB fast +
171.5 KB slow-pool spill + 2.0 KB scratch/runtime metadata; 44 of its 50 stages
tiled, 42 of them in chains).

| Board (SRAM) | TiGrIS (tiled) | TFLM (no tiling) |
|---|---|---|
| H753ZI (512 KB) | runs, 0.38 s, 219.4 KB | OOM at AllocateTensors |
| RP2350 (520 KB) | runs, 2.13 s, 219.4 KB | OOM at AllocateTensors |

- Stock TFLM with the same 480 KB arena fails `AllocateTensors` with
  `ARENA_TOO_SMALL`.
- Rewritten by `tigris export`, the model runs on stock TFLM on the H753 and
  the RP2350: `arena_used` is 413.9 KB on both, and the 1000 float32 scores are
  byte-identical to TiGrIS for all 9 inputs (`h753_st_mbv2_tflm_export`,
  `rp2350_st_mbv2_tflm_export`).
- The TiGrIS firmware fills 1859 KB of the H753's 2 MB flash.

## Trained person detection (Wake Vision)

Wake Vision's reference person detector: a MobileNetV2 (alpha 0.25, 224x224,
INT8) trained on the Wake Vision dataset, with a uint8 input and a two-class
uint8 output. Its naive activation peak is the same 735 KB, with 245 KB of
weights. TiGrIS tiles it at a 48 KB fast budget to a 219.3 KB working set
(45.9 KB fast + 171.5 KB slow-pool spill + 1.9 KB scratch/runtime metadata; 26
of its 31 stages tiled, 24 of them in chains), with bit-exact output across
boards.

| Board (SRAM) | TiGrIS (tiled) | TFLM (no tiling) |
|---|---|---|
| H753ZI (512 KB) | runs, 0.30 s, 219.3 KB | OOM at AllocateTensors |
| RP2350 (520 KB) | runs, 1.51 s, 219.3 KB | OOM at AllocateTensors |

- Stock TFLM with the same 480 KB arena fails `AllocateTensors` with
  `ARENA_TOO_SMALL`; `tigris export` estimates its arena at 1.16 MB.
- Rewritten by `tigris export`, the model runs on stock TFLM on the H753 and
  the RP2350: `arena_used` is 372.2 KB on both, and the output is identical to
  TiGrIS for all 9 inputs (`h753_wv_mbv2_tflm_export`,
  `rp2350_wv_mbv2_tflm_export`).
- The F446 is not run: the 219.3 KB working set exceeds its 128 KB SRAM.

## Reproduce

`SRIG_API_KEY=... ./scripts/run_all.sh` builds every cell, flashes and captures
on the SiliconRig lab, aggregates, and runs the parity gate. Raw serial logs land
in `results/raw/` (gitignored); the tracked artifact is `results/summary.json`,
which carries each cell's numbers, `OUTPUT_I8` and `OUTPUT_I8_SEEDED` vectors,
and deduplicated execution provenance. Both harnesses feed and print the bytes
of each model's declared input and output types, so for the trained
MobileNetV2 the vectors hold the bytes of its float32 scores. See `BUILD.md`
for the build knobs and a locally-attached-board (no-rig) path.

`results/provenance.json` binds that summary and its collector/validator to
SHA-256 digests and records the paths and hashes of all source captures. The
summary embeds the actual compiler, runtime, TFLM, CMSIS and SDK revisions;
tool and Python-environment versions; build invocations; model and firmware
hashes/sizes; for TFLM cells, the hash and size of the linked
`libtensorflow-microlite.a` and the compilers named in its `.comment` sections
(built with the toolchain TFLM downloads, which can differ from the recorded
`arm_none_eabi_gcc`); capture timestamps; and SiliconRig board identities. The
captures are not shipped in a clone, but their hashes are retained so an
obtained capture set can be checked. Host validation always checks tracked
artifact/tool hashes and also checks source-capture hashes when those
gitignored files are present.
When the complete capture set is available, it reruns the collector in a
temporary directory and requires byte-identical `summary.json` output; a clean
clone skips that reconstruction and does not report it as verified.
