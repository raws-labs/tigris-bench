# TiGrIS on an emulated Arm Cortex-M55

Runs TiGrIS-compiled INT8 plans on an emulated **Arm Cortex-M55** (QEMU
`mps3-an547` / Corstone-300) as a bare-metal firmware, and reports the output
checksum and the peak of both arenas over ARM semihosting. Weights (the `.tgrs`
plan) are loaded into DDR at `0x60000000` via QEMU `-device loader`, modelling
external XIP flash; activations are tiled into the fast arena in on-chip SRAM.

The output checksum and both peaks equal a host run of the same plan
(`tools/host_probe.c`):

| Model | Budget | Fast arena peak | Slow arena peak |
|-------|--------|-----------------|-----------------|
| **ResNet-50** backbone @224 | 512K+4M | 511.0 KB on-chip | 2352.0 KB in DDR |
| MobileNetV2-0.35 @224 | 128K+172K | 122.5 KB on-chip | 171.5 KB on-chip |
| DS-CNN | 20K | 15.6 KB on-chip | none |

KB is 1024 B. Output checksums for specific runs are in `results/provenance.json`, next to the
sha256 of the plan that produced each one. A checksum only means something
against that exact plan: these plans are gitignored build artifacts, rebuilt
from models whose heads are freshly initialized, so regenerating one changes
the checksum while leaving the memory profile identical.

## Honest caveats

- **No latency numbers.** QEMU's Cortex-M55 is functional, not cycle-accurate.
  These runs prove *correctness, tiling, and memory placement*, not speed.
- **Kernel is `s8_ref`** (portable reference). No CMSIS-NN / Helium here.

## Layout

```
firmware/   main.c, startup.c, link.ld  - bare-metal Cortex-M55 firmware
tools/      host_probe.c                - host runner: fast/slow arena peak and output checksum of a plan
            build_backbone.py           - torchvision backbone -> int8 QDQ ONNX (truncated before the head)
build.sh    build firmware.elf for a given plan (+ arena config)
run.sh      run a plan on QEMU mps3-an547
```

## Reproduce

Prerequisites: `arm-none-eabi-gcc` (13.2+), `qemu-system-arm` (8.2+, has
`mps3-an547`), the TiGrIS compiler, and a runtime checkout (the sibling repo, or
`TIGRIS_RUNTIME`).

### MobileNetV2-0.35 (both arenas on-chip)

Uses the plan of `../deployability-hil`:

```bash
PLAN=../deployability-hil/build/plans/mbv2.tgrs
./build.sh "$PLAN" MobileNetV2-0.35 -DFAST_KB=192 -DSLOW_KB=256
./run.sh   "$PLAN"
# -> OUTPUT n=10 ... ARENA fast_peak=125440 slow_peak=175616 total=301056 bytes
```

### ResNet-50 (capability demo)

```bash
# 1. Build the int8 backbone and compile a plan (needs the tigris venv).
python3 tools/build_backbone.py resnet50 224 /tmp/r50
tigris compile /tmp/r50/resnet50_bb_224.onnx -m 512K+4M -o /tmp/r50/resnet50.tgrs
# 2. Fast arena in on-chip SRAM, slow tier in DDR (the backbone's intermediates are large).
./build.sh /tmp/r50/resnet50.tgrs ResNet-50 -DFAST_KB=640 -DSLOW_DDR
./run.sh   /tmp/r50/resnet50.tgrs
# -> OUTPUT n=100352 ... ARENA fast_peak=523264 slow_peak=2408448 total=2931712 bytes
```

### Check a plan's memory profile on the host

`tools/host_probe.c` reports the fast and slow arena a plan uses and the output
checksum the firmware should print:

```bash
gcc -O2 -ffp-contract=off -I"$TIGRIS_RUNTIME/include" tools/host_probe.c \
  "$TIGRIS_RUNTIME"/src/*.c -lm -o host_probe
./host_probe plan.tgrs <slow_bytes>
```
