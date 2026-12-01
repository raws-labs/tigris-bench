"""Device-to-device parity must compare real vectors, never pass on missing ones."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_accuracy.py"


def _record(framework, output, seeded=([4, 5, 6], [-7, 8, -9]), model="ds_cnn",
            plan_model=None):
    record = {"framework": framework, "kernel": "cmsis_nn", "board": "nucleo_h753zi",
              "model": model, "status": "ok",
              "output_values": {"i8": output, "i8_seeded": [list(v) for v in seeded]}}
    if plan_model:
        record["plan_model"] = plan_model
    return record


class ParityValidatorTest(unittest.TestCase):
    def _run(self, configs):
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.json"
            summary.write_text(json.dumps({"configs": configs}))
            return subprocess.run([sys.executable, str(SCRIPT), str(summary)],
                                  capture_output=True, text=True)

    def test_identical_vectors_pass(self):
        result = self._run([_record("tigris", [1, -2, 3]), _record("tflm", [1, -2, 3])])
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_successful_records_without_vectors_fail(self):
        result = self._run([_record("tigris", []), _record("tflm", [])])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("without OUTPUT_I8", result.stdout)

    def test_one_missing_vector_fails(self):
        result = self._run([_record("tigris", [1, -2, 3]), _record("tflm", [])])
        self.assertNotEqual(result.returncode, 0)

    def test_missing_seeded_vectors_fail(self):
        result = self._run([_record("tigris", [1, -2, 3], seeded=()),
                            _record("tflm", [1, -2, 3], seeded=())])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("without OUTPUT_I8_SEEDED", result.stdout)

    def test_differing_seeded_vector_fails(self):
        result = self._run([_record("tigris", [1, -2, 3]),
                            _record("tflm", [1, -2, 3], seeded=([4, 5, 6], [-7, 8, -8]))])
        self.assertNotEqual(result.returncode, 0)

    def test_plans_of_one_source_model_with_equal_outputs_pass(self):
        result = self._run([_record("tigris", [1, -2, 3], model="mbv2_48k", plan_model="m"),
                            _record("tigris", [1, -2, 3], model="mbv2", plan_model="m")])
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("1 same-source plan", result.stdout)

    def test_plans_of_one_source_model_with_differing_outputs_fail(self):
        result = self._run([_record("tigris", [1, -2, 3], model="mbv2_48k", plan_model="m"),
                            _record("tigris", [1, -2, 4], model="mbv2", plan_model="m"),
                            _record("tflm", [1, -2, 4], model="mbv2")])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tigris/cmsis vs mbv2 tigris/cmsis: max_abs_diff=1", result.stdout)

    def test_plans_of_different_source_models_are_not_paired(self):
        result = self._run([_record("tigris", [1, -2, 3], model="mbv2", plan_model="a"),
                            _record("tigris", [1, -2, 4], model="st_mbv2", plan_model="b")])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No (board, model) cell held a comparable pair", result.stdout)


if __name__ == "__main__":
    unittest.main()
