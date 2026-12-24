"""build_cell in run_all.sh: which build failures abort the run."""

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_all.sh"


def _functions() -> str:
    text = SCRIPT.read_text()
    return "\n".join(re.search(rf"^{name}\(\) {{.*?^}}", text, re.S | re.M).group(0)
                     for name in ("build_cell", "build_or_barrier", "upload_fits"))


class BuildCellTest(unittest.TestCase):
    def build(self, board: str, model: str, cfg: str, failure: str = "") -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as root:
            # cmake configures; `cmake --build` prints `failure` and fails when it is set.
            harness = "\n".join([
                "set -euo pipefail", _functions(),
                'emit() { echo "EMIT $3"; }',
                'command_string() { REPLY="$*"; }',
                'cmake() { if [ "$1" = --build ]; then echo "$FAILURE" >&2; [ -z "$FAILURE" ]; fi; }',
                f"HERE={root} PLAN_DIR={root} NPROC=1 TC=x EXPLICIT_CELLS=0",
                "TIGRIS_RUNTIME_ROOT=x TIGRIS_CORTEX_M_ROOT=x TIGRIS_COMPILER=x",
                "declare -A RIG=([h753]=stm32-h753 [f446]=stm32-f446)",
                "declare -A TB=([h753]=nucleo_h753zi [f446]=nucleo_f446re)",
                f"mkdir -p {root}/build",
                f"build_cell {board} {model} {cfg}"])
            return subprocess.run(["bash", "-c", harness], text=True, capture_output=True,
                                  env={"FAILURE": failure, "PATH": "/usr/bin:/bin"})

    def test_a_tracked_tigris_cell_is_flashed(self):
        built = self.build("h753", "ds_cnn", "cmsis_nn")
        self.assertEqual(built.returncode, 0, built.stderr)
        self.assertIn("EMIT h753_ds_cnn_cmsis_nn", built.stdout)

    def test_a_tracked_tigris_cell_that_fails_to_build_aborts(self):
        for failure in ("error: injected", "region FLASH overflowed by 10 bytes"):
            built = self.build("h753", "ds_cnn", "cmsis_nn", failure)
            self.assertEqual(built.returncode, 1, failure)
            self.assertNotIn("BARRIER", built.stdout)

    def test_mobilenet_on_the_f446_reports_its_link_overflow(self):
        built = self.build("f446", "mbv2", "cmsis_nn", "region FLASH overflowed by 10 bytes")
        self.assertEqual(built.returncode, 0, built.stderr)
        self.assertIn("BARRIER: f446/mbv2/cmsis_nn does not fit (link overflow)", built.stdout)
        self.assertNotIn("EMIT", built.stdout)

    def test_mobilenet_on_the_f446_that_fails_otherwise_aborts(self):
        built = self.build("f446", "mbv2", "cmsis_nn", "error: injected")
        self.assertEqual(built.returncode, 1)
        self.assertIn("ERROR: f446/mbv2/cmsis_nn failed to build", built.stderr)


if __name__ == "__main__":
    unittest.main()
