import subprocess
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


class RepositoryLayoutTests(unittest.TestCase):
    def _is_ignored(self, path: str) -> bool:
        return subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=REPO,
            check=False,
        ).returncode == 0

    def test_python_package_data_directory_is_not_ignored(self):
        self.assertFalse(
            self._is_ignored("src/aidetect/data/__init__.py"),
            "src/aidetect/data must be tracked; root data/ ignore pattern is too broad",
        )

    def test_frozen_inference_bundle_is_not_ignored(self):
        self.assertFalse(
            self._is_ignored(
                "artifacts/models/clipdino_mean_latefusion_v1.npz"
            ),
            "frozen inference artifacts must be tracked; models/ is too broad",
        )


if __name__ == "__main__":
    unittest.main()
