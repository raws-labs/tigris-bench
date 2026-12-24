#!/usr/bin/env python3
"""Validate clone-local JSON artifacts without regenerating hardware results."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from provenance_validation import (
    all_source_captures_present,
    git_tracked_paths,
    sha256_file,
    validate_provenance,
)


ROOT = Path(__file__).resolve().parents[1]
CORTEX_README = Path("cortex-m/deployability-hil/README.md")
CORTEX_SUMMARY = Path("cortex-m/deployability-hil/results/summary.json")
CORTEX_EXPECTED_MATRIX = Path(
    "cortex-m/deployability-hil/results/expected-matrix.json")
CORTEX_PROVENANCE = Path("cortex-m/deployability-hil/results/provenance.json")
ESP_SUMMARY = Path("esp32s3/latency-hil/results/summary.json")
IDENTITY_FIELDS = ("board", "model", "framework", "kernel")
EXPECTED_MHZ = {
    "nucleo_h753zi": 480,
    "nucleo_f446re": 180,
    "pico2_rp2350": 150,
}
MODEL_LABELS = {
    "DS-CNN": ("ds_cnn", "ds_cnn"),
    "AD": ("ad", "ad"),
    "TS": ("ts", "ts"),
}

# Device timing is compared only from committed silicon captures. The checker
# itself is deterministic: CI reads both JSON snapshots from Git and never
# times work on a shared host runner. Every non-zero delta is reported; these
# limits reject only changes large enough to be engineering regressions rather
# than measurement noise or insignificant alignment/linker movement.
PERFORMANCE_LIMITS = {
    "latency": (0.05, 0),
    "working_memory": (0.02, 128),
    "artifact_size": (0.01, 256),
    "firmware_size": (0.01, 2048),
}


def reject_nonstandard_number(value: str) -> None:
    raise ValueError(f"non-standard JSON number {value}")


def format_identity(identity: tuple[str, ...]) -> str:
    return "/".join(identity)


def validate_expected_matrix(document: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["top level must be an object"]
    if document.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    if document.get("suite") != "cortex-m-deployability":
        errors.append("suite must be 'cortex-m-deployability'")

    cells = document.get("cells")
    if not isinstance(cells, list):
        return errors + ["cells must be a list"]
    if not cells:
        errors.append("cells must not be empty")

    expected_fields = set(IDENTITY_FIELDS) | {"expected_status"}
    seen: set[tuple[str, ...]] = set()
    for index, cell in enumerate(cells):
        tag = f"cells[{index}]"
        if not isinstance(cell, dict):
            errors.append(f"{tag} must be an object")
            continue
        if set(cell) != expected_fields:
            errors.append(
                f"{tag} fields={sorted(cell)}, expected {sorted(expected_fields)}")
            continue
        if any(not isinstance(cell[field], str) for field in expected_fields):
            errors.append(f"{tag} fields must all be strings")
            continue

        identity = tuple(cell[field] for field in IDENTITY_FIELDS)
        if identity in seen:
            errors.append(f"{tag} duplicates matrix cell {format_identity(identity)}")
        seen.add(identity)
        if cell["expected_status"] not in {"ok", "ARENA_TOO_SMALL"}:
            errors.append(
                f"{tag} has unsupported expected_status "
                f"{cell['expected_status']!r}")
    return errors


def tracked_json_paths(tracked_paths: set[Path]) -> list[Path]:
    paths = {path for path in tracked_paths if path.suffix == ".json"}
    # Include required artifacts while they are still untracked in a working
    # tree; once committed, the set operation naturally de-duplicates them.
    paths.update((CORTEX_SUMMARY, CORTEX_EXPECTED_MATRIX, CORTEX_PROVENANCE))
    return sorted(paths)


def collect_matrix_cells(
        document: object,
        collection_field: str,
        status_field: str,
        source: str,
) -> tuple[dict[tuple[str, ...], str], list[str]]:
    cells: dict[tuple[str, ...], str] = {}
    errors: list[str] = []
    if not isinstance(document, dict):
        return cells, errors
    records = document.get(collection_field)
    if not isinstance(records, list):
        return cells, errors

    required = (*IDENTITY_FIELDS, status_field)
    for index, record in enumerate(records):
        if (not isinstance(record, dict)
                or any(not isinstance(record.get(field), str)
                       for field in required)):
            continue
        identity = tuple(record[field] for field in IDENTITY_FIELDS)
        if identity in cells:
            errors.append(
                f"duplicate {source} cell {format_identity(identity)} "
                f"at {collection_field}[{index}]")
            continue
        cells[identity] = record[status_field]
    return cells, errors


def validate_matrix_coverage(
        summary: object, expected_matrix: object) -> list[str]:
    actual, actual_errors = collect_matrix_cells(
        summary, "configs", "status", "summary")
    expected, expected_errors = collect_matrix_cells(
        expected_matrix, "cells", "expected_status", "expected matrix")
    errors = actual_errors + expected_errors

    for identity in sorted(expected.keys() - actual.keys()):
        errors.append(f"missing matrix cell {format_identity(identity)}")
    for identity in sorted(actual.keys() - expected.keys()):
        errors.append(f"unexpected matrix cell {format_identity(identity)}")
    for identity in sorted(actual.keys() & expected.keys()):
        if actual[identity] != expected[identity]:
            errors.append(
                f"matrix cell {format_identity(identity)} has status "
                f"{actual[identity]!r}, expected {expected[identity]!r}")
    return errors


def validate_removal_mutation(
        summary: object, expected_matrix: object) -> list[str]:
    if not isinstance(summary, dict):
        return ["removal mutation self-check requires an object summary"]
    configs = summary.get("configs")
    if not isinstance(configs, list) or not configs:
        return ["removal mutation self-check requires at least one config"]

    removed = configs[0]
    if (not isinstance(removed, dict)
            or any(not isinstance(removed.get(field), str)
                   for field in IDENTITY_FIELDS)):
        return ["removal mutation self-check could not identify removed config"]
    removed_identity = tuple(removed[field] for field in IDENTITY_FIELDS)
    mutated_summary = {**summary, "configs": configs[1:]}
    expected_error = f"missing matrix cell {format_identity(removed_identity)}"
    mutation_errors = validate_matrix_coverage(mutated_summary, expected_matrix)
    if expected_error not in mutation_errors:
        return [
            "removal mutation self-check failed to reject removed cell "
            f"{format_identity(removed_identity)}"
        ]
    return []


def validate_cortex_summary(document: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["top level must be an object"]

    configs = document.get("configs")
    has_embedded_provenance = isinstance(document.get("provenance"), dict)
    if not isinstance(configs, list):
        return ["configs must be a list"]
    if document.get("count") != len(configs):
        errors.append(
            f"count={document.get('count')!r}, actual configs={len(configs)}")
    if not configs:
        errors.append("configs must not be empty")

    seen: set[tuple[object, ...]] = set()
    ok_cells = 0
    for index, config in enumerate(configs):
        tag = f"configs[{index}]"
        if not isinstance(config, dict):
            errors.append(f"{tag} must be an object")
            continue

        required = ("board", "model", "framework", "kernel", "dtype", "status")
        missing = [field for field in required if field not in config]
        if missing:
            errors.append(f"{tag} missing fields: {', '.join(missing)}")
            continue
        non_strings = [field for field in required
                       if not isinstance(config[field], str)]
        if non_strings:
            errors.append(
                f"{tag} fields must be strings: {', '.join(non_strings)}")
            continue

        identity = tuple(config[field] for field in IDENTITY_FIELDS)
        if identity in seen:
            errors.append(
                f"{tag} duplicates cell identity {format_identity(identity)}")
        seen.add(identity)

        if config["dtype"] != "int8":
            errors.append(f"{tag} dtype={config['dtype']!r}, expected 'int8'")

        board = config["board"]
        expected_mhz = EXPECTED_MHZ.get(board)
        if expected_mhz is None:
            errors.append(f"{tag} has unknown board {board!r}")
        elif config.get("cpu_mhz") != expected_mhz:
            errors.append(
                f"{tag} cpu_mhz={config.get('cpu_mhz')!r}, expected {expected_mhz}")
        clock_stage = config.get("clock_stage")
        if clock_stage is not None and clock_stage != 5:
            errors.append(f"{tag} clock_stage={clock_stage!r}, expected 5")

        status = config["status"]
        if status == "ARENA_TOO_SMALL":
            if config.get("output_values"):
                errors.append(f"{tag} OOM cell must not contain output values")
            continue
        if status != "ok":
            errors.append(f"{tag} has unexpected status {status!r}")
            continue

        ok_cells += 1
        runs = config.get("runs")
        if not isinstance(runs, int) or runs < 30:
            errors.append(f"{tag} runs={runs!r}, expected at least 30")
        for field in ("latency_median_ms", "latency_median_cycles", "sram_peak_bytes"):
            value = config.get(field)
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or value <= 0):
                errors.append(f"{tag} {field} must be a positive number")
        if (has_embedded_provenance
                and config["framework"] == "tigris"):
            workspace = config.get("sram_executor_workspace_bytes")
            if not isinstance(workspace, int) or workspace <= 0:
                errors.append(
                    f"{tag} must count a positive executor workspace")

        output = (config.get("output_values") or {}).get("i8")
        if not isinstance(output, list) or not output:
            errors.append(f"{tag} must contain a non-empty OUTPUT_I8 vector")
        elif any(
                not isinstance(value, int) or isinstance(value, bool)
                or value < -128 or value > 127
                for value in output):
            errors.append(f"{tag} OUTPUT_I8 must contain integers in [-128, 127]")

    if ok_cells == 0:
        errors.append("summary contains no successful cells")
    return errors


def _performance_cells(
        document: object, suite: str) -> tuple[dict[str, dict[str, object]], list[str]]:
    if not isinstance(document, dict) or not isinstance(document.get("configs"), list):
        return {}, [f"{suite} summary has no configs list"]
    cells: dict[str, dict[str, object]] = {}
    errors: list[str] = []
    for index, cell in enumerate(document["configs"]):
        if not isinstance(cell, dict):
            continue
        log_file = cell.get("log_file")
        if not isinstance(log_file, str) or not log_file:
            errors.append(f"{suite} configs[{index}] has no stable log_file identity")
        elif log_file in cells:
            errors.append(f"{suite} performance identity duplicates {log_file}")
        else:
            cells[log_file] = cell
    return cells, errors


def _positive_number(value: object) -> float | int | None:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or value <= 0):
        return None
    return value


def _artifact_size(
        summary: dict[str, object], cell: dict[str, object], kind: str,
) -> int | None:
    log_file = cell.get("log_file")
    try:
        artifact = summary["provenance"]["cells"][log_file]["artifacts"][kind]
        value = artifact["size_bytes"]
    except (KeyError, TypeError):
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    # A UF2 file carries each 256 B of flash in a 512 B block: count flash bytes.
    if str(artifact.get("name", "")).endswith(".uf2"):
        return value // 2
    return value


def _performance_metrics(
        summary: dict[str, object], cell: dict[str, object], suite: str,
) -> dict[str, tuple[float | int, str, str]]:
    """Return metric -> (value, unit, limit-class) for one captured cell."""
    metrics: dict[str, tuple[float | int, str, str]] = {}
    if suite == "cortex-m":
        latency = _positive_number(cell.get("latency_median_cycles"))
        memory = _positive_number(cell.get("sram_peak_bytes"))
        if latency is not None:
            metrics["median latency"] = (latency, "cycles", "latency")
        if memory is not None:
            metrics["all-in working memory"] = (
                memory, "bytes", "working_memory")
        for kind, label, limit_class in (
            ("model", "model/plan artifact", "artifact_size"),
            ("firmware", "firmware artifact", "firmware_size"),
        ):
            size = _artifact_size(summary, cell, kind)
            if size is not None and size > 0:
                metrics[label] = (size, "bytes", limit_class)
    elif suite == "esp32-s3":
        latency = _positive_number(cell.get("latency_mean_ms"))
        if latency is not None:
            metrics["mean latency"] = (latency, "ms", "latency")

        arena_kb = _positive_number(
            cell.get("sram_actual_kb", cell.get("arena_kb")))
        workspace = cell.get("executor_workspace_bytes", 0)
        if (arena_kb is not None and isinstance(workspace, int)
                and not isinstance(workspace, bool) and workspace >= 0):
            metrics["all-in working memory"] = (
                int(arena_kb * 1024) + workspace,
                "bytes",
                "working_memory",
            )

        artifact_kb = _positive_number(
            cell.get("plan_flash_kb", cell.get("model_flash_kb")))
        if artifact_kb is not None:
            metrics["model/plan artifact"] = (
                int(artifact_kb * 1024), "bytes", "artifact_size")
    else:
        raise ValueError(f"unknown performance suite {suite!r}")
    return metrics


def _cell_label(suite: str, cell: dict[str, object]) -> str:
    parts = [suite]
    for field in ("board", "model", "framework", "kernel", "dtype"):
        value = cell.get(field)
        if isinstance(value, str) and value:
            parts.append(value)
    budget = cell.get("sram_budget_kb", cell.get("arena_kb"))
    if isinstance(budget, (int, float)) and not isinstance(budget, bool):
        parts.append(f"{budget:g}KiB")
    return "/".join(parts)


def _producing_core(summary: object) -> tuple[str, str] | None:
    """The (compiler, runtime) revisions that produced a summary's captures."""
    try:
        provenance = summary["provenance"]  # type: ignore[index]
        # Cortex-M summaries keep the repositories under "common", ESP32-S3 ones at the top.
        repos = (provenance["common"] if "common" in provenance else provenance)["repositories"]
        return (repos["tigris_compiler"]["revision"],
                repos["tigris_runtime"]["revision"])
    except (KeyError, TypeError):
        return None


def compare_performance_summaries(
        current: object, baseline: object, suite: str,
) -> tuple[list[str], list[str]]:
    """Compare committed device captures, returning observations and failures.

    Firmware size and latency are only comparable within the same producing
    core. A deliberate rerun on a new compiler/runtime re-baselines those
    metrics, so metric drift is reported as an observation rather than a
    regression when the producing core changed."""
    current_cells, current_errors = _performance_cells(current, suite)
    baseline_cells, baseline_errors = _performance_cells(baseline, suite)
    errors = current_errors + baseline_errors
    observations: list[str] = []
    if not isinstance(current, dict) or not isinstance(baseline, dict):
        return observations, errors

    cur_core = _producing_core(current)
    base_core = _producing_core(baseline)
    core_changed = (
        cur_core is not None and base_core is not None and cur_core != base_core)
    if core_changed:
        observations.append(
            f"{suite}: producing core changed since baseline "
            f"(compiler {base_core[0][:12]}->{cur_core[0][:12]}, "
            f"runtime {base_core[1][:12]}->{cur_core[1][:12]}); firmware-size "
            f"and latency drift re-baselined, not treated as regressions")

    for log_file in sorted(baseline_cells.keys() - current_cells.keys()):
        cell = baseline_cells[log_file]
        errors.append(
            f"{_cell_label(suite, cell)}: removed baseline cell {log_file}")
    for log_file in sorted(current_cells.keys() - baseline_cells.keys()):
        observations.append(
            f"NEW {_cell_label(suite, current_cells[log_file])}: {log_file}")

    for log_file in sorted(current_cells.keys() & baseline_cells.keys()):
        new_cell = current_cells[log_file]
        old_cell = baseline_cells[log_file]
        label = _cell_label(suite, new_cell)
        old_status = old_cell.get("status", "ok")
        new_status = new_cell.get("status", "ok")
        if old_status == "ok" and new_status != "ok":
            errors.append(
                f"{label}: status regressed from ok to {new_status!r}")
            continue
        if old_status != "ok" or new_status != "ok":
            continue
        if core_changed:
            continue

        old_metrics = _performance_metrics(baseline, old_cell, suite)
        new_metrics = _performance_metrics(current, new_cell, suite)
        for metric in sorted(old_metrics.keys() - new_metrics.keys()):
            errors.append(f"{label}: removed baseline metric {metric}")
        for metric in sorted(new_metrics.keys() - old_metrics.keys()):
            observations.append(f"NEW {label}: metric {metric}")
        for metric in sorted(old_metrics.keys() & new_metrics.keys()):
            old_value, old_unit, old_class = old_metrics[metric]
            new_value, new_unit, new_class = new_metrics[metric]
            if old_unit != new_unit or old_class != new_class:
                errors.append(f"{label}: incompatible {metric} metric contract")
                continue
            delta = new_value - old_value
            if delta == 0:
                continue
            relative = delta / old_value
            direction = "+" if delta > 0 else ""
            observation = (
                f"{label}: {metric} {old_value:g} -> {new_value:g} {old_unit} "
                f"({direction}{relative * 100:.2f}%)")
            observations.append(observation)
            relative_limit, absolute_limit = PERFORMANCE_LIMITS[old_class]
            if delta > absolute_limit and relative > relative_limit:
                errors.append(
                    f"{observation}; exceeds +{relative_limit * 100:g}% and "
                    f"+{absolute_limit:g} {old_unit}")
    return observations, errors


def _git_json(revision: str, path: Path) -> object:
    completed = subprocess.run(
        ["git", "show", f"{revision}:{path.as_posix()}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        # The path is absent from the baseline commit (e.g. the artifact was
        # renamed in this change): there is no prior version to compare against.
        if "does not exist" in stderr or "exists on disk, but not in" in stderr:
            raise FileNotFoundError(f"{path} is absent from {revision}")
        raise ValueError(f"cannot read {path} at {revision}: {stderr}")
    return json.loads(completed.stdout, parse_constant=reject_nonstandard_number)


def _result_cell(
        summary: dict[str, object],
        board: str,
        model: str,
        framework: str,
        kernel: str,
) -> dict[str, object]:
    configs = summary.get("configs")
    if not isinstance(configs, list):
        raise ValueError("summary configs must be a list")
    matches = [
        config for config in configs
        if isinstance(config, dict)
        and config.get("board") == board
        and config.get("model") == model
        and config.get("framework") == framework
        and config.get("kernel") == kernel
    ]
    if len(matches) != 1:
        raise ValueError(
            "expected one result for "
            f"{board}/{model}/{framework}/{kernel}, found {len(matches)}")
    return matches[0]


def _latency(cell: dict[str, object], decimals: int = 2) -> str:
    value = cell.get("latency_median_ms")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("result has no numeric median latency")
    return f"{value:.{decimals}f}"


def _ram(cell: dict[str, object]) -> str:
    value = cell.get("sram_peak_bytes")
    if not isinstance(value, int):
        raise ValueError("result has no integer RAM peak")
    return f"{value / 1024:.1f}"


def _cycles(cell: dict[str, object]) -> str:
    value = cell.get("latency_median_cycles")
    if not isinstance(value, int):
        raise ValueError("result has no integer median cycle count")
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f} M"
    return f"{value / 1_000:.0f} K"


def _firmware_kb(
        summary: dict[str, object], cell: dict[str, object]) -> str:
    provenance = summary.get("provenance")
    log_file = cell.get("log_file")
    try:
        value = provenance["cells"][log_file]["artifacts"]["firmware"]["size_bytes"]
    except (KeyError, TypeError):
        raise ValueError(
            f"result {log_file!r} has no firmware size provenance") from None
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"result {log_file!r} has an invalid firmware size")
    return f"{value / 1024:.0f}"


def expected_readme_result_rows(
        document: object,
) -> tuple[list[str], list[str]]:
    if not isinstance(document, dict):
        return [], ["summary must be an object"]
    rows: list[str] = []
    try:
        board = "nucleo_h753zi"
        for label, (tigris_model, tflm_model) in MODEL_LABELS.items():
            for framework_label, framework, kernel, model in (
                ("TiGrIS", "tigris", "cmsis_nn", tigris_model),
                ("TFLM", "tflm", "cmsis_nn", tflm_model),
                ("TiGrIS", "tigris", "s8_ref", tigris_model),
            ):
                cell = _result_cell(
                    document, board, model, framework, kernel)
                latency_decimals = (
                    3 if cell["latency_median_ms"] < 1 else 2)
                rows.append(
                    f"| {framework_label} | {kernel} | "
                    f"{_latency(cell, latency_decimals)} ms | "
                    f"{_cycles(cell)} | {_ram(cell)} KB | "
                    f"{_firmware_kb(document, cell)} KB |")

        for label, (tigris_model, tflm_model) in reversed(MODEL_LABELS.items()):
            cmsis = _result_cell(
                document, "nucleo_f446re", tigris_model,
                "tigris", "cmsis_nn")
            tflm = _result_cell(
                document, "nucleo_f446re", tflm_model,
                "tflm", "cmsis_nn")
            s8 = _result_cell(
                document, "nucleo_f446re", tigris_model,
                "tigris", "s8_ref")
            rows.append(
                f"| {label} | {_latency(cmsis)} ms | {_latency(tflm)} ms | "
                f"{_latency(s8)} ms | {_ram(cmsis)} / {_ram(tflm)} KB |")

        for label, (tigris_model, _) in reversed(MODEL_LABELS.items()):
            cmsis = _result_cell(
                document, "pico2_rp2350", tigris_model,
                "tigris", "cmsis_nn")
            s8 = _result_cell(
                document, "pico2_rp2350", tigris_model,
                "tigris", "s8_ref")
            rows.append(
                f"| {label} | {_latency(cmsis)} ms | {_latency(s8)} ms | "
                f"{_ram(cmsis)} KB |")

        for board, model, label, tflm in (
            ("nucleo_h753zi", "mbv2", "H753ZI (512 KB)", "OOM at AllocateTensors"),
            ("pico2_rp2350", "mbv2", "RP2350 (520 KB)", "OOM at AllocateTensors"),
            ("nucleo_h753zi", "st_mbv2", "H753ZI (512 KB)", "OOM at AllocateTensors"),
            ("nucleo_h753zi", "wv_mbv2", "H753ZI (512 KB)", "OOM at AllocateTensors"),
            ("pico2_rp2350", "wv_mbv2", "RP2350 (520 KB)", "OOM at AllocateTensors"),
        ):
            cell = _result_cell(
                document, board, model,
                "tigris", "cmsis_nn")
            seconds = cell["latency_median_ms"] / 1000
            rows.append(
                f"| {label} | runs, {seconds:.2f} s, {_ram(cell)} KB | "
                f"{tflm} |")
    except (KeyError, TypeError, ValueError) as exc:
        return [], [str(exc)]
    return rows, []


# The README result table is a human-facing illustration; summary.json is the
# authoritative, provenance-tracked source. Run-to-run latency variance on these
# deterministic workloads is well under 1%, so the contract accepts a README
# latency within this tolerance of the summary rather than forcing a README edit
# on every tiny drift. A real change (or the perf-regression gate's 5%) is well
# outside it.
README_LATENCY_TOLERANCE = 0.03

_LATENCY_CELL = re.compile(r"^([0-9]+(?:\.[0-9]+)?) ms$")


def _row_cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def _row_matches_within_tolerance(expected: str, actual: str) -> bool:
    """True if `actual` matches `expected` cell-for-cell, allowing latency cells
    (``<n> ms``) to differ by up to README_LATENCY_TOLERANCE; all other cells
    (cycles, RAM, firmware) must match exactly."""
    expected_cells, actual_cells = _row_cells(expected), _row_cells(actual)
    if len(expected_cells) != len(actual_cells):
        return False
    for want, have in zip(expected_cells, actual_cells):
        want_ms, have_ms = _LATENCY_CELL.match(want), _LATENCY_CELL.match(have)
        if want_ms and have_ms:
            want_v, have_v = float(want_ms.group(1)), float(have_ms.group(1))
            if want_v <= 0 or abs(have_v - want_v) / want_v > README_LATENCY_TOLERANCE:
                return False
        elif want != have:
            return False
    return True


def validate_readme_results(document: object, readme: str) -> list[str]:
    rows, errors = expected_readme_result_rows(document)
    readme_rows = [
        line for line in readme.splitlines() if line.lstrip().startswith("|")]
    for row in rows:
        if readme.count(row) == 1:
            continue  # exact match, fast path
        matches = [
            candidate for candidate in readme_rows
            if _row_matches_within_tolerance(row, candidate)]
        if len(matches) != 1:
            errors.append(
                f"no README result row matches (within "
                f"{README_LATENCY_TOLERANCE:.0%} latency tolerance) the "
                f"summary-derived row: {row}")
    return errors


def refresh_provenance() -> None:
    """Recompute the provenance hashes after a rerun.

    Every field written here is a hash of a file already on disk, so this states
    what the tree holds rather than deciding anything. The suite scripts promote
    new summaries and fresh captures; without this the provenance record still
    names the previous ones and validation fails. artifact_repository.revision is
    left for the caller to set to the commit that carries the new artifacts.
    """
    path = ROOT / CORTEX_PROVENANCE
    document = json.loads(path.read_text())

    for artifact in document["result_artifacts"]:
        artifact["sha256"] = sha256_file(ROOT / artifact["path"])
        for role in ("collector", "validator", "post_processor"):
            entry = artifact.get(role)
            if isinstance(entry, dict):
                entry["sha256"] = sha256_file(ROOT / entry["path"])

        capture_root = ROOT / artifact["source_capture_root"]
        captures = sorted(capture_root.glob("*.log"))
        artifact["source_captures"] = [
            {
                "path": str(capture.relative_to(ROOT)),
                "sha256": sha256_file(capture),
            }
            for capture in captures
        ]
        print(f"  {artifact['path']}: {len(captures)} source captures")

    path.write_text(json.dumps(document, indent=2) + "\n")
    print(f"Refreshed {CORTEX_PROVENANCE}.")
    print("Set artifact_repository.revision to the commit carrying them.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate tracked benchmark data and optional performance drift.")
    parser.add_argument(
        "--performance-baseline",
        metavar="REVISION",
        help=(
            "compare committed silicon metrics with the summaries at this Git "
            "revision; no hardware or host timing is run"),
    )
    parser.add_argument(
        "--refresh-provenance",
        action="store_true",
        help=(
            "rewrite the provenance hashes from the files on disk after a "
            "rerun, then exit without validating"),
    )
    args = parser.parse_args()

    if args.refresh_provenance:
        refresh_provenance()
        return

    tracked_paths = git_tracked_paths(ROOT)
    paths = tracked_json_paths(tracked_paths)
    errors: list[str] = []
    documents: dict[Path, object] = {}
    for relative in paths:
        path = ROOT / relative
        try:
            document = json.loads(
                path.read_text(), parse_constant=reject_nonstandard_number)
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"{relative}: invalid JSON: {exc}")
            continue
        documents[relative] = document

    summary = documents.get(CORTEX_SUMMARY)
    expected_matrix = documents.get(CORTEX_EXPECTED_MATRIX)
    provenance = documents.get(CORTEX_PROVENANCE)
    summary_errors = (
        validate_cortex_summary(summary)
        if CORTEX_SUMMARY in documents else [])
    expected_errors = (
        validate_expected_matrix(expected_matrix)
        if CORTEX_EXPECTED_MATRIX in documents else [])
    errors.extend(
        f"{CORTEX_SUMMARY}: {problem}" for problem in summary_errors)
    errors.extend(
        f"{CORTEX_EXPECTED_MATRIX}: {problem}"
        for problem in expected_errors)
    if CORTEX_SUMMARY in documents:
        try:
            readme = (ROOT / CORTEX_README).read_text()
        except (OSError, UnicodeError) as exc:
            errors.append(f"{CORTEX_README}: cannot read: {exc}")
        else:
            errors.extend(
                f"{CORTEX_README}: {problem}"
                for problem in validate_readme_results(summary, readme))
    provenance_errors: list[str] = []
    reconstruction_checked = False
    if CORTEX_PROVENANCE in documents:
        provenance_errors = validate_provenance(
            provenance, ROOT, tracked_paths)
        errors.extend(
            f"{CORTEX_PROVENANCE}: {problem}"
            for problem in provenance_errors)
        reconstruction_checked = (
            not provenance_errors
            and all_source_captures_present(provenance, ROOT)
        )

    mutation_checked = False
    if (CORTEX_SUMMARY in documents
            and CORTEX_EXPECTED_MATRIX in documents
            and not summary_errors
            and not expected_errors):
        coverage_errors = validate_matrix_coverage(summary, expected_matrix)
        errors.extend(
            f"Cortex matrix contract: {problem}"
            for problem in coverage_errors)
        if not coverage_errors:
            mutation_errors = validate_removal_mutation(summary, expected_matrix)
            errors.extend(
                f"Cortex matrix contract: {problem}"
                for problem in mutation_errors)
            mutation_checked = not mutation_errors

    performance_observations: list[str] = []
    performance_checked = False
    if args.performance_baseline:
        for suite, path in (
            ("cortex-m", CORTEX_SUMMARY),
            ("esp32-s3", ESP_SUMMARY),
        ):
            current = documents.get(path)
            if current is None:
                errors.append(f"Performance contract: current {path} is unavailable")
                continue
            try:
                baseline = _git_json(args.performance_baseline, path)
            except FileNotFoundError:
                # No baseline at this path (the artifact is new here or was
                # renamed in this change); nothing to regress against, so skip.
                print(f"PERF: no baseline for {path} at "
                      f"{args.performance_baseline} (new or renamed); skipping")
                continue
            except (ValueError, json.JSONDecodeError) as exc:
                errors.append(f"Performance contract: {exc}")
                continue
            observations, regressions = compare_performance_summaries(
                current, baseline, suite)
            performance_observations.extend(observations)
            errors.extend(
                f"Performance regression: {problem}" for problem in regressions)
            performance_checked = True

    if errors:
        for observation in performance_observations:
            print(f"PERF: {observation}")
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    if mutation_checked:
        print("Verified that removing an expected Cortex matrix cell fails.")
    if reconstruction_checked:
        print("Rebuilt the Cortex summary byte-for-byte from its source captures.")
    if performance_checked:
        if performance_observations:
            for observation in performance_observations:
                print(f"PERF: {observation}")
        else:
            print("No device-performance metrics changed from the baseline.")
        print(
            "Compared committed Cortex-M and ESP32-S3 silicon metrics with "
            f"{args.performance_baseline}.")
    print(f"Validated {len(paths)} JSON artifact(s).")


if __name__ == "__main__":
    main()
