# Building and running the Cortex-M deployability benchmark

This is the how-to. For the why and the experiment design, see `README.md`.

Status: runs on hardware. NUCLEO-H753ZI (Cortex-M7 @ 480 MHz), NUCLEO-F446RE
(Cortex-M4F @ 180 MHz), and Raspberry Pi Pico 2 / RP2350 (Cortex-M33 @ 150 MHz),
DS-CNN / anomaly-detection / timeseries models, TiGrIS (cmsis_nn + s8_ref) vs
TFLite Micro, bit-exact device-to-device. See `README.md` for the results table.

## Prerequisites (host)

```bash
# ARM cross toolchain (need sudo - run yourself)
sudo apt install gcc-arm-none-eabi binutils-arm-none-eabi

# Python deps: the SiliconRig SDK (remote flash + serial) + the result scripts
pip install siliconrig          # or: pip install -e <path to srig-python>
pip install numpy rich
```

`run_all.sh` flashes + captures on the SiliconRig remote lab, so it needs
`SRIG_API_KEY` in the environment (and `SRIG_BASE_URL` if self-hosted). To
reproduce on a locally-attached board instead, see "Manual steps" below.

`run_all.sh` builds from this suite's pinned releases in `../../core-versions.json`:
`../../common/fetch_core.py` clones the TiGrIS compiler, runtime and
tigris-cortex-m at their release tags into `../../build/core/` and installs the
compiler from the published `tigris-ml` wheel. Setting `TIGRIS_*_ROOT` yourself,
with `TIGRIS_ALLOW_UNPINNED_CORE=1`, is only for an explicitly non-canonical
development run, whose captures are never promoted.

## One-shot: build, flash, capture, validate the whole matrix

```bash
export SRIG_API_KEY=...                    # SiliconRig auth
scripts/run_all.sh                         # all 3 boards x all models x all configs
scripts/run_all.sh h753                    # one board
BENCH_MODELS=ds_cnn BENCH_CONFIGS="cmsis_nn tflm" scripts/run_all.sh f446   # one parity pair
```

The parity gate needs both cells of a pair in the same run: a subset with no complete pair fails it.

Cells outside the tracked matrix (TFLM on the RP2350, MobileNetV2 TFLM on the
F446, st_mbv2 off the H753, mbv2_48k) build only when the boards, `BENCH_MODELS` and
`BENCH_CONFIGS` all name them, for example
`BENCH_MODELS=mbv2 BENCH_CONFIGS="cmsis_nn tflm tflm_export" scripts/run_all.sh rp2350`.
Such a TFLM cell that overflows flash or RAM at the link is reported as a barrier
with the overflow sizes and is not flashed, and such an RP2350 image over the
4 MiB upload limit is skipped.

This vendors CMSIS (first run), builds each (board, model, config), flashes +
captures each on the SiliconRig remote lab until `BENCH_DONE`, writes
`results/summary.json`, and runs the device-to-device parity gate. Raw serial logs
land in `results/raw/` (gitignored; `summary.json` is the tracked artifact). Each
raw capture also carries a machine-readable provenance record for the exact
repositories, dependencies, tools, build invocation, model, firmware, linked
TFLM library (TFLM cells), and allocated board. Collection fails if that
evidence is missing or incomplete.

## Manual steps

```bash
# 1. Vendor CMSIS-NN 6d9d61d8 (v7.0.0 plus 29 commits) + CMSIS-Core v6.3.0 + ST H7 device pack
third_party/fetch.sh

# 2. Configure + build (CMSIS-NN backend, DS-CNN INT8 plan)
cmake -S . -B build/h753_cmsis_nn \
  -DCMAKE_TOOLCHAIN_FILE=../../tigris-runtime/cmake/arm-none-eabi.cmake \
  -DTIGRIS_BOARD=nucleo_h753zi \
  -DBENCH_KERNEL=cmsis_nn
cmake --build build/h753_cmsis_nn -j
# -> build/h753_cmsis_nn/tigris_bench.bin  (+ a size report: code/rodata vs RAM)

# 3. Flash a locally-attached board (no extra tooling): copy the .bin to the
#    ST-LINK mass-storage drive
cp build/h753_cmsis_nn/tigris_bench.bin /media/$USER/NOD_H753ZI/

# 4. Capture the run (board resets and prints over USART3 -> VCP)
cat /dev/ttyACM0 > results/raw/h753_cmsis_nn.log   # stop at BENCH_DONE (Ctrl-C)

# 5. Table + parity
python3 scripts/results.py results/raw/ -o results/summary.json
python3 scripts/validate_accuracy.py               # defaults to results/summary.json
```

## TFLM baseline lib (per core)

The TFLM firmware links a prebuilt `libtensorflow-microlite.a`, one per core. Build
it from the vendored `third_party/tflite-micro` (uses the same pinned CMSIS-NN as
TiGrIS, `6d9d61d8`, so the kernels are byte-identical). The CMake picks the lib for
the board's core via `BOARD_TFLM_ARCH` in `board.cmake`.

Build it with `BUILD_TYPE=release_with_logs` (TFLM's recommended benchmark build:
`-DNDEBUG`, error strings kept). The `default` build leaves debug asserts/checks on,
which makes it ~5-10% slower and would unfairly handicap the TFLM latency baseline.

```bash
cd third_party/tflite-micro
PATH="$PWD/tensorflow/lite/micro/tools/make/downloads/gcc_embedded/bin:$PATH" \
  make -f tensorflow/lite/micro/tools/make/Makefile \
  TARGET=cortex_m_generic TARGET_ARCH=cortex-m7+fp \   # H753: m7 ; F446: cortex-m4+fp
  BUILD_TYPE=release_with_logs OPTIMIZED_KERNEL_DIR=cmsis_nn microlite -j
# -> gen/cortex_m_generic_<arch>_release_with_logs_cmsis_nn_gcc/lib/libtensorflow-microlite.a
```

For the RP2350 use `TARGET_ARCH=cortex-m33 FLOAT=softfp`: the pico-sdk builds with
`-mfloat-abi=softfp`, and TFLM's cortex-m33 default (`hard`) does not link with it.

The `PATH` line selects the toolchain TFLM's make downloads (pinned in
`tensorflow/lite/micro/tools/make/arm_gcc_download.sh`), so the library's gcc
can differ from the one that builds the firmware. `run_all.sh` records the
library's SHA-256, its size and the compilers named in its `.comment` sections
as `artifacts.tflm_library` of each TFLM capture.

Then build the TFLM firmware: `-DBENCH_FRAMEWORK=tflm -DTFLM_MODEL=<model>`
(e.g. `ds_cnn` / `ad` / `ts`; for an exported model, `-DTFLM_MODEL=mbv2_export
-DTFLM_MODEL_DIR=<dir holding mbv2_export_tflite_i8.h>`), and on the F446 add
`-DTFLM_ARENA_BYTES=32768` (the 128 KB default would eat the whole SRAM). The CMake finds the lib via
`TFLM_BUILD_TYPE` (default `release_with_logs`); set it to match what you built.

## RP2350 (Pico 2) firmware

The RP2350 has no on-board debugger, so it is a SEPARATE pico-sdk project
(`boards/pico2_rp2350/`) that links the same TiGrIS runtime + CMSIS-NN. It needs
`PICO_SDK_PATH` and a built `picotool`.

```bash
PICO_SDK_PATH=~/pico/pico-sdk cmake -S boards/pico2_rp2350 -B build/pico_ts_cmsis \
  -Dpicotool_DIR=~/pico/picotool/install/lib/cmake/picotool \
  -DBENCH_KERNEL=cmsis_nn -DTIGRIS_PLAN=<abs path to a .tgrs> -DBENCH_MODEL=ts
cmake --build build/pico_ts_cmsis -j            # -> tigris_pico_bench.uf2
# Flash a locally-attached Pico: reboot to BOOTSEL, load the UF2, then capture
picotool load -f build/pico_ts_cmsis/tigris_pico_bench.uf2 && picotool reboot
cat /dev/ttyACM0 > results/raw/pico_ts_cmsis.log   # stop at BENCH_DONE
```

The TFLM baseline is the same project with `-DBENCH_FRAMEWORK=tflm
-DTFLM_MODEL=<model> [-DTFLM_MODEL_DIR=<dir>] -DTFLM_ARENA_BYTES=<bytes>` in place of
the plan (-> `tflm_pico_bench.uf2`). SiliconRig takes at most 4 MiB per image, and a
UF2 is about twice its binary, so `run_all.sh` skips a larger one.

## Knobs

| CMake var | Default | Meaning |
|---|---|---|
| `TIGRIS_BOARD` | `nucleo_h753zi` | board under `boards/<name>/` (`nucleo_h753zi` \| `nucleo_f446re`; RP2350 is a separate pico-sdk build) |
| `BENCH_FRAMEWORK` | `tigris` | `tigris` or `tflm` |
| `BENCH_KERNEL` | `cmsis_nn` | TiGrIS backend: `cmsis_nn` or `s8_ref` |
| `BENCH_OPT_LEVEL` | `-O2` | optimization for ALL benchmark code; consistent across boards + matches TFLM's `-O2` kernels (the clean-CMake default would otherwise be `-O0`) |
| `TIGRIS_PLAN` | `ds_cnn_i8.tgrs` | the `.tgrs` plan embedded in flash (compile at a budget that fits the board) |
| `TIGRIS_CODEGEN` | sibling TiGrIS venv CLI | `tigris` executable used to generate the backend deployment core during the build |
| `TIGRIS_RUNTIME_ROOT` | sibling `tigris-runtime` | exact runtime checkout compiled into the firmware; `run_all.sh` binds this to the checkout it validates and records |
| `TIGRIS_FAST_ARENA_BYTES` | `131072` | static fast arena backing store; the harness provisions only the size the runtime reports for the plan (`tigris_cmsis_nn_fast_arena_required` or `tigris_fast_arena_required`) so the compactor engages and the measured RAM is the true minimum |
| `TIGRIS_SLOW_ARENA_BYTES` | `262144` | slow arena backing store; use `8192` on the F446 |
| `BENCH_MODEL` | `ds_cnn` | model name the TiGrIS cell reports (required in the RP2350 build) |
| `TFLM_MODEL` | `ds_cnn` | TFLM model: `<name>_tflite_i8.h` in `TFLM_MODEL_DIR` |
| `TFLM_MODEL_DIR` | `../../models/output` | directory holding the TFLM model header |
| `TFLM_ARENA_BYTES` | `131072` | TFLM tensor arena; use `32768` on the F446 |
| `TFLM_BUILD_TYPE` | `release_with_logs` | TFLM microlite build type (must match the `gen/` lib you built) |

## Notes / open items

- **Clock:** each board runs at its rated speed (H753 480 MHz, F446 180 MHz,
  RP2350 150 MHz), with a safe fallback. The harness prints `CLOCK_DIAG: stage=5`
  on success, and `results.py` **rejects** any run whose `cpu_mhz` is off the
  per-board rated clock (`EXPECTED_MHZ`), so a silent fallback can't be published.
  Cycle counts are the clock-independent metric; ms is at the rated clock. (The
  STM32s read core cycles via DWT CYCCNT; the RP2350 uses its hardware us timer,
  as its DWT under-counts XIP-stall cycles.)
- **RAM metric:** `sram_peak_bytes` is the MEASURED runtime working set, directly
  comparable to TFLM's `arena_used_bytes`. For TiGrIS it is the fast + slow arena
  high-water + CMSIS-NN scratch + the runtime tensor table + the caller-owned
  executor workspace; the harness provisions the fast-arena size the runtime
  reports for the plan, so the executor's reactive compactor engages and the
  figure is the true minimum, not a lazy bump high-water. (Provision a generous arena and the same
  model reports far more RAM - that is a measurement artifact, not a real cost.)
- **Vendor pins** (`fetch.sh`): CMSIS-NN `6d9d61d8` (matches TFLM's bundled
  pin), CMSIS-Core `45dab712`, cmsis-device-h7 `de8243d2`,
  cmsis-device-f4 `3c77349`, and TFLM `074b75f8`. Every checkout is asserted
  against its full commit. RP2350 runs likewise assert pico-sdk `a1438dff`.
- **Parity** is checked device-to-device by `scripts/validate_accuracy.py` (reads
  `results/summary.json` by default, which carries each cell's `OUTPUT_I8`; pass a
  `results/raw/` dir to read logs instead). It groups by (board, model) and compares
  the int8 `OUTPUT_I8` vectors of `tigris/cmsis_nn` vs `tflm/cmsis_nn` and of the
  `tflm_export` cell vs both (bit-exact), and `tigris/s8_ref` vs
  `tigris/cmsis_nn` (+-1 LSB requant nudge), each on the constant input and on
  the `BENCH_PARITY_VECTORS` (default 8) seeded inputs of
  `harness/parity_input.h` (`OUTPUT_I8_SEEDED` lines). A (board, model)
  with no TFLM baseline is reported INCOMPLETE, never silently passed. The host
  ORT/tflite interpreter is NOT a valid baseline (different kernels).
