import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
SCRIPTS = (
    "VFL_governance_framework_eFLINT_integration.py",
    "VFL_governance_framework_eFLINT_integration_lite.py",
)


class SimulationTests(unittest.TestCase):
    def run_simulation(self, script, *options):
        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                [sys.executable, str(DIRECTORY / script), "--rounds", "2",
                 "--output-dir", output_dir, *options],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            outputs = list(Path(output_dir).glob("vfl_test_results_*.json"))
            self.assertEqual(len(outputs), 1)
            return json.loads(outputs[0].read_text(encoding="utf-8"))

    def test_training_without_eflint_is_not_marked_compliant(self):
        result = self.run_simulation(SCRIPTS[0], "--without-eflint")
        self.assertFalse(result["metadata"]["eflint_enabled"])
        self.assertEqual([row["compliant"] for row in result["results"]], [None, None])
        self.assertTrue(all(row["accuracy"] is not None for row in result["results"]))

    @unittest.skipUnless(os.environ.get("EFLINT_TEST_DOCKER_IMAGE"), "set EFLINT_TEST_DOCKER_IMAGE to run eFLINT tests")
    def test_authorized_and_withdrawn_consent(self):
        image = os.environ["EFLINT_TEST_DOCKER_IMAGE"]
        for script in SCRIPTS:
            for withdrawal, expected in ((False, [True, True]), (True, [True, False])):
                with self.subTest(script=script, withdrawal=withdrawal):
                    options = ["--docker-image", image]
                    if withdrawal:
                        options.extend(["--withdraw-consent-round", "2"])
                    result = self.run_simulation(script, *options)
                    self.assertTrue(result["metadata"]["eflint_enabled"])
                    self.assertEqual([row["compliant"] for row in result["results"]], expected)
                    self.assertEqual(result["results"][1]["accuracy"] is None, withdrawal)


if __name__ == "__main__":
    unittest.main()
