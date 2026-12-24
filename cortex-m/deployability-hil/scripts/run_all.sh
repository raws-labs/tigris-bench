#!/usr/bin/env bash
# Build every (board, model, config), flash + capture each on the SiliconRig HIL
# lab, then collect + validate. The Cortex-M analog of
# ../esp32s3/latency-hil/scripts/run_all.sh: there the device is on local USB; here the
# three boards (NUCLEO-H753ZI, NUCLEO-F446RE, Pico 2 / RP2350) live in the
# SiliconRig remote lab and the SDK abstracts the programmer (.bin via st-flash,
# .uf2 via picotool) and the serial console.
#
# Usage:   ./run_all.sh [board ...]                 # default: h753 f446 rp2350
#   env:   BENCH_MODELS="ds_cnn ad ts mbv2 mbv2_48k st_mbv2 wv_mbv2"  # subset
#                                                   # (mbv2_48k: mbv2 planned at 48K)
#          BENCH_CONFIGS="cmsis_nn s8_ref tflm tflm_export"  # subset of configs
#          Cells outside the tracked matrix (DS-CNN, AD and TS TFLM on the
#          RP2350, MobileNetV2 TFLM and st_mbv2 on the F446, mbv2_48k off the
#          H753) build only when the boards, BENCH_MODELS and BENCH_CONFIGS all
#          name them.
#          SRIG_API_KEY=...                         # required (rig auth)
#          TIGRIS_ALLOW_UNPINNED_CORE=1             # start off the pinned core
# Output:  results/raw/<board>_<model>_<config>.log -> results/summary.json
#          Captures naming a core other than the pins land in
#          results/unpinned-raw/ and promote nothing.
#
# Needs: arm-none-eabi-gcc, cmake, the pico-sdk (RP2350), the release_with_logs
# TFLM libs (see BUILD.md), and python3 with the `siliconrig` SDK + numpy / rich.
# TFLM headers come from ../../models/output. TiGrIS plans are compiled fresh
# from the same .tflite files into build/plans for each run, next to the
# `tigris export` rewrites the tflm_export cells run on stock TFLM.
set -euo pipefail

: "${SRIG_API_KEY:?set SRIG_API_KEY (SiliconRig auth) before running}"

HERE="$(cd "$(dirname "$0")/.." && pwd)"
# The pinned releases are fetched into build/core unless every root is given
# explicitly (development runs; the pin check then refuses a canonical run).
if [ -z "${TIGRIS_COMPILER_ROOT:-}${TIGRIS_RUNTIME_ROOT:-}${TIGRIS_CORTEX_M_ROOT:-}" ]; then
    core_env="$(python3 "$HERE/../../common/fetch_core.py" --suite cortex-m/deployability-hil)"
    eval "$core_env"
fi
: "${TIGRIS_COMPILER_ROOT:?set every core root or none}"
: "${TIGRIS_RUNTIME_ROOT:?set every core root or none}"
: "${TIGRIS_CORTEX_M_ROOT:?set every core root or none}"
TC="$TIGRIS_RUNTIME_ROOT/cmake/arm-none-eabi.cmake"
MODELS_DIR="$(cd "$HERE/../../models/output" && pwd)"
PLAN_DIR="${TIGRIS_PLAN_DIR:-$HERE/build/plans}"
TIGRIS_COMPILER="${TIGRIS_COMPILER:-$TIGRIS_COMPILER_ROOT/.venv/bin/tigris}"
RAW="$HERE/results/raw"
UNPINNED="$HERE/results/unpinned-raw"
PICO_SDK="${PICO_SDK_PATH:-$HOME/pico/pico-sdk}"
PICOTOOL="${PICOTOOL_DIR:-$HOME/pico/picotool/install/lib/cmake/picotool}"
PICO_SDK_COMMIT="a1438dff1d38bd9c65dbd693f0e5db4b9ae91779"
NPROC="$(nproc)"

CORE_CHECK_ARGS=(
    --suite cortex-m/deployability-hil
    --compiler-root "$TIGRIS_COMPILER_ROOT"
    --runtime-root "$TIGRIS_RUNTIME_ROOT"
    --cortex-m-root "$TIGRIS_CORTEX_M_ROOT"
)
if [ "${TIGRIS_ALLOW_UNPINNED_CORE:-0}" = 1 ]; then
    CORE_CHECK_ARGS+=(--allow-unpinned)
fi
python3 "$HERE/../../common/check_core_versions.py" "${CORE_CHECK_ARGS[@]}"

# Every capture embeds repositories.<repo>.dirty and the collector rejects a
# dirty run, so a tracked modification anywhere here voids the whole matrix.
# Find that now rather than after every flash. These are the four repositories
# results.py requires to be clean; check_core_versions.py covers tigris-cortex-m.
DIRTY_REPOS=()
for entry in \
        "benchmark:$HERE/../.." \
        "tigris_compiler:$TIGRIS_COMPILER_ROOT" \
        "tigris_runtime:$TIGRIS_RUNTIME_ROOT" \
        "tflite_micro:$HERE/third_party/tflite-micro"; do
    name="${entry%%:*}"; path="${entry#*:}"
    [ -e "$path/.git" ] || continue
    path="$(cd "$path" && pwd)"
    if [ -n "$(git -C "$path" status --short --untracked-files=no)" ]; then
        DIRTY_REPOS+=("$name ($path)")
    fi
done
if [ "${#DIRTY_REPOS[@]}" -gt 0 ]; then
    echo "ERROR: tracked modifications would be recorded as a dirty capture:" >&2
    for repo in "${DIRTY_REPOS[@]}"; do echo "  $repo" >&2; done
    echo "Commit or stash before running; the collector rejects dirty captures." >&2
    exit 1
fi

CANONICAL_RUN=0
if [ "$#" -eq 0 ] \
        && [ -z "${BENCH_MODELS+x}" ] \
        && [ -z "${BENCH_CONFIGS+x}" ]; then
    CANONICAL_RUN=1
fi
EXPLICIT_CELLS=0
if [ "$#" -gt 0 ] && [ -n "${BENCH_MODELS:-}" ] && [ -n "${BENCH_CONFIGS:-}" ]; then
    EXPLICIT_CELLS=1
fi
BOARDS=("$@"); [ "${#BOARDS[@]}" -eq 0 ] && BOARDS=(h753 f446 rp2350)
read -r -a MODELS  <<< "${BENCH_MODELS:-ds_cnn ad ts mbv2 mbv2_48k st_mbv2 wv_mbv2}"
read -r -a CONFIGS <<< "${BENCH_CONFIGS:-cmsis_nn s8_ref tflm tflm_export}"

declare -A RIG=( [h753]=stm32-h753 [f446]=stm32-f446 [rp2350]=rp2350 )
declare -A TB=(  [h753]=nucleo_h753zi [f446]=nucleo_f446re )

if [[ " ${BOARDS[*]} " == *" rp2350 "* ]]; then
    actual_pico_sdk="$(git -C "$PICO_SDK" rev-parse HEAD)"
    if [ "$actual_pico_sdk" != "$PICO_SDK_COMMIT" ]; then
        echo "[error] pico-sdk HEAD $actual_pico_sdk != pinned $PICO_SDK_COMMIT" >&2
        exit 1
    fi
fi

mkdir -p "$RAW" "$HERE/build"
"$HERE/third_party/fetch.sh"          # vendor CMSIS-NN / CMSIS_6 / device headers if missing

echo "Compiling current TiGrIS plans..."
python3 "$HERE/scripts/prepare_tigris_plans.py" \
    --compiler "$TIGRIS_COMPILER" --models-dir "$MODELS_DIR" \
    --output-dir "$PLAN_DIR" "${MODELS[@]}"

MANIFEST="$(mktemp)"
RUN_RAW="$(mktemp -d)"
COLLECTED_SUMMARY="$(mktemp)"
trap 'rm -f "$MANIFEST" "$COLLECTED_SUMMARY"; rm -rf "$RUN_RAW"' EXIT
# rigtype, firmware, log name, timeout, embedded model, exact CMake invocation,
# linked TFLM library (empty for TiGrIS cells)
emit() { printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$6" "${7:-}" >> "$MANIFEST"; }
command_string() { printf -v REPLY '%q ' "$@"; REPLY="${REPLY% }"; }

build_cell() {   # board model config
    local board=$1 model=$2 cfg=$3
    # The MobileNetV2 models: untrained mbv2 (also planned at 48K as mbv2_48k),
    # trained st_mbv2 and wv_mbv2.
    local large=0; [[ "$model" = *mbv2* ]] && large=1
    # Combinations that don't exist:
    [ "$large" = 1 ] && [ "$cfg" = s8_ref ] && return 0                          # MobileNetV2 reference is impractically slow
    [ "$cfg" = tflm_export ] && [ "$large" = 0 ] && return 0                     # export rewrites only MobileNetV2
    [ "$model" = wv_mbv2 ] && [ "$board" = f446 ] && return 0                    # its 277 KiB of arenas exceed the F446 SRAM
    [ "$model" = mbv2_48k ] && [[ "$cfg" = tflm* ]] && return 0                  # a plan budget; TFLM runs the file as mbv2
    # Outside the tracked matrix, built only when every dimension is named. These
    # cells report a link overflow or an oversized image as their result; a
    # tracked cell that fails to build aborts the run.
    local extra=0
    [ "$board" = rp2350 ] && [[ "$cfg" = tflm* ]] && [ "$large" = 0 ] && extra=1
    [ "$board" = f446 ] && [ "$large" = 1 ] && [[ "$cfg" = tflm* ]] && extra=1
    [ "$board" = f446 ] && [ "$model" = st_mbv2 ] && extra=1
    [ "$board" != h753 ] && [ "$model" = mbv2_48k ] && extra=1
    [ "$extra" = 1 ] && [ "$EXPLICIT_CELLS" -eq 0 ] && return 0

    local bd="$HERE/build/${board}_${model}_${cfg}"
    local to=180; [ "$cfg" = s8_ref ] && to=300; [ "$large" = 1 ] && to=600
    # The 32 KiB plan budget excludes backend scratch. Keep enough physical
    # backing for the budget plus the exact CMSIS-NN reservation computed by
    # the runtime; reported RAM uses measured high-water, not this capacity.
    local plan="$PLAN_DIR/${model}.tgrs" fast=65536 slow=8192
    [ "$large" = 1 ] && fast=163840 && slow=327680

    if [ "$board" = rp2350 ] && [[ "$cfg" = tflm* ]]; then
        # The H753 cells' arena for MobileNetV2: most of the 520 KB SRAM.
        local tflm_model="$model" tflm_dir="$MODELS_DIR" arena=32768
        [ "$large" = 1 ] && arena=491520
        [ "$cfg" = tflm_export ] && tflm_model="${model}_export" && tflm_dir="$PLAN_DIR"
        local -a configure=(cmake -S "$HERE/boards/pico2_rp2350" -B "$bd"
            -Dpicotool_DIR="$PICOTOOL" -DBENCH_FRAMEWORK=tflm \
            -DTFLM_MODEL="$tflm_model" -DTFLM_MODEL_DIR="$tflm_dir" \
            -DTIGRIS_CORTEX_M_ROOT="$TIGRIS_CORTEX_M_ROOT" \
            -DTFLM_ARENA_BYTES=$arena)
        command_string "${configure[@]}"; local configure_command="$REPLY"
        if [ "$extra" = 0 ]; then
            PICO_SDK_PATH="$PICO_SDK" "${configure[@]}" >/dev/null
            PICO_SDK_PATH="$PICO_SDK" cmake --build "$bd" -j"$NPROC" >/dev/null
        elif ! PICO_SDK_PATH="$PICO_SDK" build_or_barrier "$board" "$model" "$cfg" "$bd" \
                "${configure[@]}" || ! upload_fits "$bd/tflm_pico_bench.uf2"; then
            return 0
        fi
        emit "${RIG[$board]}" "$bd/tflm_pico_bench.uf2" \
             "${board}_${model}_${cfg}" "$to" \
             "$tflm_dir/${tflm_model}_tflite_i8.h" "$configure_command" \
             "$(cat "$bd/tflm_lib.path")"
        return 0
    fi

    if [ "$board" = rp2350 ]; then
        local -a configure=(cmake -S "$HERE/boards/pico2_rp2350" -B "$bd"
            -Dpicotool_DIR="$PICOTOOL" -DBENCH_KERNEL="$cfg" -DTIGRIS_PLAN="$plan" \
            -DBENCH_MODEL="$model" \
            -DTIGRIS_CODEGEN="$TIGRIS_COMPILER" \
            -DTIGRIS_RUNTIME_ROOT="$TIGRIS_RUNTIME_ROOT" \
            -DTIGRIS_CORTEX_M_ROOT="$TIGRIS_CORTEX_M_ROOT" \
            -DTIGRIS_FAST_ARENA_BYTES=$fast -DTIGRIS_SLOW_ARENA_BYTES=$slow)
        command_string "${configure[@]}"; local configure_command="$REPLY"
        PICO_SDK_PATH="$PICO_SDK" "${configure[@]}" >/dev/null
        PICO_SDK_PATH="$PICO_SDK" cmake --build "$bd" -j"$NPROC" >/dev/null
        if [ "$extra" = 1 ] && ! upload_fits "$bd/tigris_pico_bench.uf2"; then
            return 0
        fi
        emit "${RIG[$board]}" "$bd/tigris_pico_bench.uf2" \
             "${board}_${model}_${cfg}" "$to" "$plan" "$configure_command"
        return 0
    fi

    local common=(-S "$HERE" -B "$bd" -DCMAKE_TOOLCHAIN_FILE="$TC"
                  -DTIGRIS_RUNTIME_ROOT="$TIGRIS_RUNTIME_ROOT"
                  -DTIGRIS_CORTEX_M_ROOT="$TIGRIS_CORTEX_M_ROOT"
                  -DTIGRIS_BOARD="${TB[$board]}")
    if [[ "$cfg" = tflm* ]]; then
        # ~480 KB for MobileNetV2: most of the H753 SRAM; the stock model still OOMs.
        # On the F446, 96 KiB is what its 128 KB SRAM leaves after stack and heap.
        local arena=32768
        if [ "$large" = 1 ]; then
            arena=491520; [ "$board" = f446 ] && arena=98304
        fi
        local tflm_model="$model" tflm_dir="$MODELS_DIR"
        [ "$cfg" = tflm_export ] && tflm_model="${model}_export" && tflm_dir="$PLAN_DIR"
        local -a configure=(cmake "${common[@]}" -DBENCH_FRAMEWORK=tflm
                            -DTFLM_MODEL="$tflm_model" -DTFLM_MODEL_DIR="$tflm_dir"
                            -DTFLM_ARENA_BYTES=$arena)
        command_string "${configure[@]}"; local configure_command="$REPLY"
        if [ "$extra" = 0 ]; then
            "${configure[@]}" >/dev/null
            cmake --build "$bd" -j"$NPROC" >/dev/null
        elif ! build_or_barrier "$board" "$model" "$cfg" "$bd" "${configure[@]}"; then
            return 0
        fi
        emit "${RIG[$board]}" "$bd/tflm_bench.bin" \
             "${board}_${model}_${cfg}" "$to" \
             "$tflm_dir/${tflm_model}_tflite_i8.h" "$configure_command" \
             "$(cat "$bd/tflm_lib.path")"
    else
        local -a configure=(cmake "${common[@]}" -DBENCH_KERNEL="$cfg"
                            -DBENCH_MODEL="$model"
                            -DTIGRIS_PLAN="$plan" -DTIGRIS_CODEGEN="$TIGRIS_COMPILER"
                            -DTIGRIS_FAST_ARENA_BYTES=$fast
                            -DTIGRIS_SLOW_ARENA_BYTES=$slow)
        command_string "${configure[@]}"; local configure_command="$REPLY"
        # MobileNetV2 on the F446: the firmware with its plan exceeds 512 KB
        # flash and the working set 128 KB SRAM, so its link overflow is the
        # result. Any other cell that fails to build aborts the run.
        if [ "$extra" = 0 ] && ! { [ "$board" = f446 ] && [ "$large" = 1 ]; }; then
            "${configure[@]}" >/dev/null
            cmake --build "$bd" -j"$NPROC" >/dev/null
        elif ! build_or_barrier "$board" "$model" "$cfg" "$bd" "${configure[@]}"; then
            return 0
        fi
        emit "${RIG[$board]}" "$bd/tigris_bench.bin" \
             "${board}_${model}_${cfg}" "$to" "$plan" "$configure_command"
    fi
}

# Configures and builds a cell whose link overflow is its result (the flash/RAM
# barrier): reported, not flashed, return 1. Any other failure is a broken
# build and aborts.
build_or_barrier() {   # board model config build-dir configure-command...
    local board=$1 model=$2 cfg=$3 bd=$4; shift 4
    if "$@" > "$bd.build.log" 2>&1 \
     && cmake --build "$bd" -j"$NPROC" >> "$bd.build.log" 2>&1; then
        return 0
    fi
    if ! grep -q "region .* overflowed\|will not fit in region" "$bd.build.log"; then
        echo "ERROR: ${board}/${model}/${cfg} failed to build (see $bd.build.log)" >&2
        exit 1
    fi
    echo "  BARRIER: ${board}/${model}/${cfg} does not fit (link overflow):"
    grep -o "region [^ ]* overflowed by [0-9]* bytes" "$bd.build.log" | sort -u | sed 's/^/    /'
    return 1
}

# SiliconRig takes at most 4 MiB per uploaded image.
upload_fits() {    # firmware
    local size; size="$(stat -c %s "$1")"
    if [ "$size" -gt 4194304 ]; then
        echo "  SKIP: $1 is $size bytes, over the 4 MiB upload limit"
        return 1
    fi
}

echo "Building..."
for board in "${BOARDS[@]}"; do
    for model in "${MODELS[@]}"; do
        for cfg in "${CONFIGS[@]}"; do
            echo "  build ${board}_${model}_${cfg}"
            build_cell "$board" "$model" "$cfg"
        done
    done
done

echo "Flashing + capturing on SiliconRig..."
python3 - "$MANIFEST" "$RUN_RAW" "$HERE" "$TIGRIS_COMPILER_ROOT" \
    "$TIGRIS_RUNTIME_ROOT" "$TIGRIS_CORTEX_M_ROOT" "$PICO_SDK" "$HERE/../../esp32s3/latency-hil/requirements.txt" <<'PY'
import collections
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from siliconrig import Client
from siliconrig.serial import SerialTimeout

manifest, raw, bench_root, compiler_root, runtime_root, cortex_m_root, pico_sdk, requirements = map(
    Path, sys.argv[1:])


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(*args):
    return subprocess.run(
        args, check=True, capture_output=True, text=True).stdout.strip()


def git_state(path):
    if not (path / ".git").exists():
        return None
    state = {
        "revision": command("git", "-C", str(path), "rev-parse", "HEAD"),
        "dirty": bool(command(
            "git", "-C", str(path), "status", "--short",
            "--untracked-files=no")),
    }
    tag = subprocess.run(
        ["git", "-C", str(path), "describe", "--tags", "--exact-match"],
        text=True, capture_output=True)
    if tag.returncode == 0:
        state["tag"] = tag.stdout.strip()
    return state


def artifact(path):
    path = Path(path)
    return {
        "name": path.name,
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size,
    }


def compilers(path):
    """Distinct .comment strings of an archive: the compilers that built it."""
    dump = command("arm-none-eabi-readelf", "-p", ".comment", str(path))
    return sorted({m.group(1).strip() for m in re.finditer(
        r"^\s*\[\s*[0-9a-f]+\]\s+(.+)$", dump, re.MULTILINE)})


def checked_python_environment(path):
    model_packages = {"onnx", "onnxruntime", "numpy", "tensorflow"}
    packages = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise RuntimeError(f"mutable Python requirement is not allowed: {line}")
        name, expected = line.split("==", 1)
        if name not in model_packages:
            continue
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(
                f"Python environment mismatch: {name}=={actual}, expected {expected}")
        packages[name] = actual
    return {"requirements_sha256": sha256(path), "packages": packages}


repositories = {
    "benchmark": git_state(bench_root.parents[1]),
    "tigris_compiler": git_state(compiler_root),
    "tigris_runtime": git_state(runtime_root),
    "tigris_cortex_m": git_state(cortex_m_root),
    "tflite_micro": git_state(bench_root / "third_party/tflite-micro"),
}
for name in ("benchmark", "tigris_compiler", "tigris_runtime", "tigris_cortex_m"):
    if repositories[name] is None:
        raise RuntimeError(f"{name} is not a Git checkout")

dependency_dirs = {
    "CMSIS-NN": "CMSIS-NN",
    "CMSIS-Core": "CMSIS_6",
    "cmsis-device-f4": "cmsis-device-f4",
    "cmsis-device-h7": "cmsis-device-h7",
}
dependencies = {
    name: command(
        "git", "-C", str(bench_root / "third_party" / directory),
        "rev-parse", "HEAD")
    for name, directory in dependency_dirs.items()
}
tools = {
    "arm_none_eabi_gcc": command("arm-none-eabi-gcc", "--version").splitlines()[0],
    "cmake": command("cmake", "--version").splitlines()[0],
    "pico_sdk_revision": (
        git_state(pico_sdk)["revision"] if git_state(pico_sdk) else None),
}
common = {
    "repositories": repositories,
    "dependencies": dependencies,
    "tools": tools,
    "host_model_environment": checked_python_environment(requirements),
    "siliconrig_sdk_version": importlib.metadata.version("siliconrig"),
}

cells = collections.defaultdict(list)
for line in open(manifest):
    bt, fw, name, to, model, configure, library = line.rstrip("\n").split("\t")
    cells[bt].append((fw, name, float(to), model, configure, library))

c = Client()


def open_session(bt, tries=5, delay=8):
    """Open a board session, retrying transient SiliconRig handshake timeouts.

    The remote lab occasionally times out the websocket handshake when a board
    session is opened (seen intermittently across boards). The per-cell loop
    already tolerates capture timeouts; this makes the session open itself
    resilient so one flaky connect does not abort the whole matrix.
    """
    for attempt in range(tries):
        cm = c.session(board=bt)
        try:
            return cm.__enter__(), cm
        except Exception as exc:
            try:
                cm.__exit__(type(exc), exc, exc.__traceback__)
            except Exception:
                pass
            if attempt == tries - 1:
                raise
            print(f"  {bt}: session open failed ({type(exc).__name__}); "
                  f"retry {attempt + 1}/{tries - 1} in {delay}s")
            time.sleep(delay)


try:
    for bt, items in cells.items():
        print(f"-- {bt} ({len(items)} cells) --")
        s, session_cm = open_session(bt)        # one session per board: avoids 503 on rapid realloc
        try:
            info = s.info()
            specs = info.get("board_specs")
            if isinstance(specs, str):
                try:
                    specs = json.loads(specs)
                except json.JSONDecodeError:
                    pass
            board = {
                "siliconrig_board_id": info.get("board_id"),
                "board_type": info.get("board_type", bt),
                "specs": specs,
            }
            if not board["siliconrig_board_id"]:
                raise RuntimeError("SiliconRig did not report the allocated board ID")
            for fw, name, to, model, configure, library in items:
                log, status = "", "ok"
                try:
                    s.flash(fw, timeout=300)     # bridge uploads can take ~2.5 minutes
                    log = s.serial.read_until("BENCH_DONE", timeout=to)
                except SerialTimeout:
                    status = "TIMEOUT"
                except Exception as e:
                    status = f"ERR:{type(e).__name__}"
                provenance = {
                    **common,
                    "captured_at_utc": datetime.now(timezone.utc).isoformat().replace(
                        "+00:00", "Z"),
                    "build": {"configure_command": configure},
                    "artifacts": {
                        "model": artifact(model),
                        "firmware": artifact(fw),
                    },
                    "board": board,
                }
                if library:
                    provenance["artifacts"]["tflm_library"] = {
                        **artifact(library), "compilers": compilers(library)}
                if log and not log.endswith("\n"):
                    log += "\n"
                log += "BENCH_PROVENANCE:" + json.dumps(
                    provenance, sort_keys=True, separators=(",", ":")) + "\n"
                with open(f"{raw}/{name}.log", "w") as f:
                    f.write(log)
                rl = next((l for l in log.splitlines() if l.startswith("BENCH_RESULT")), f"status={status}")
                print(f"  {name}: {rl[:140]}")
        finally:
            try:
                session_cm.__exit__(None, None, None)
            except Exception:
                pass
finally:
    c.close()
PY

echo ""
echo "Collecting + validating..."
python3 "$HERE/scripts/results.py" "$RUN_RAW" \
    -o "$COLLECTED_SUMMARY" --require-provenance

# cmsis_nn is the common member of every parity pair (vs tflm and tflm_export
# across frameworks, vs s8_ref within TiGrIS, vs the same model at its default
# plan budget), so it alone decides whether anything is comparable. The
# validator reports a missing partner as INCOMPLETE.
if [[ " ${CONFIGS[*]} " == *" cmsis_nn "* ]]; then
    python3 "$HERE/scripts/validate_accuracy.py" "$COLLECTED_SUMMARY"
else
    echo "Skipping parity: this subset has no cmsis_nn cell to compare against."
fi

# Promote only a completely collected invocation. A subset updates its selected
# raw logs but cannot silently replace the canonical summary.
#
# What decides publication is the core the captures actually name, not the
# startup override. TIGRIS_ALLOW_UNPINNED_CORE lets a run begin against
# checkouts that differ from core-versions.json, which is also the state of a
# re-pin rerun: the pins move first and the old summary still names the old
# core, so the startup check cannot tell that case from a scratch build. After
# collection the captures settle it. results/raw is what the tracked summary's
# provenance record is reconstructed from, so captures naming anything other
# than the pinned core go to results/unpinned-raw and promote nothing.
if ! python3 - "$COLLECTED_SUMMARY" "$HERE/../../core-versions.json" "$HERE/../../common" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[3])
from check_core_versions import suite_repositories

summary = json.loads(Path(sys.argv[1]).read_text())
pins = json.loads(Path(sys.argv[2]).read_text())["suites"]["cortex-m/deployability-hil"]
try:
    captured = summary["provenance"]["common"]["repositories"]
except (KeyError, TypeError):
    print("captures carry no common provenance block", file=sys.stderr)
    raise SystemExit(1)

mismatched = []
for repo, (_, want) in suite_repositories(pins).items():
    got = (captured.get(repo) or {}).get("tag")
    if got != want:
        mismatched.append(f"{repo}: captured {got}, pinned {want}")
if mismatched:
    for line in mismatched:
        print(line, file=sys.stderr)
    raise SystemExit(1)
PY
then
    echo "Captures do not name the pinned core; not publishing." >&2
    mkdir -p "$UNPINNED"
    cp "$RUN_RAW"/*.log "$UNPINNED"/
    echo "Captures in $UNPINNED; results/raw and the summary are unchanged." >&2
    exit 0
fi

cp "$RUN_RAW"/*.log "$RAW"/
SUMMARY_OUTPUT="${BENCH_SUMMARY_OUTPUT:-}"
if [ "$CANONICAL_RUN" -eq 1 ]; then
    SUMMARY_OUTPUT="${SUMMARY_OUTPUT:-$HERE/results/summary.json}"
fi
if [ -n "$SUMMARY_OUTPUT" ]; then
    # A run that lost cells to a wedged programmer still reaches this point with
    # a well-formed summary. Promotion is what makes it the tracked result, so
    # the expected matrix is checked here and not only after the fact.
    python3 - "$COLLECTED_SUMMARY" "$HERE/results/expected-matrix.json" \
            "$HERE/../../common" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[3])
from validate_tracked_json import validate_matrix_coverage  # noqa: E402

summary = json.loads(Path(sys.argv[1]).read_text())
expected = json.loads(Path(sys.argv[2]).read_text())
errors = validate_matrix_coverage(summary, expected)
if errors:
    print("ERROR: refusing to promote an incomplete matrix:", file=sys.stderr)
    for error in errors:
        print(f"  {error}", file=sys.stderr)
    raise SystemExit(1)
print(f"Matrix complete: {len(expected['cells'])} expected cells all present.")
PY
    mkdir -p "$(dirname "$SUMMARY_OUTPUT")"
    cp "$COLLECTED_SUMMARY" "$SUMMARY_OUTPUT"
    echo "Promoted summary to $SUMMARY_OUTPUT"
else
    echo "Subset run complete; canonical summary left unchanged."
fi
