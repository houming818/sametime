import subprocess
import unittest
from unittest.mock import patch

from s1_pretrained_gpu_health import read_health


class HealthTests(unittest.TestCase):
    @patch("s1_pretrained_gpu_health.subprocess.run")
    def test_limit_and_finite_guards(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout="270, 80, 55, 120, 10\n")
        self.assertEqual(read_health()["power_limit_w"], 270.0)
        for output in ("350, 80, 55, 120, 10\n", "nan, 80, 55, 120, 10\n", "270, 80\n"):
            run.return_value.stdout = output
            with self.assertRaises(RuntimeError):
                read_health()


if __name__ == "__main__":
    unittest.main()
