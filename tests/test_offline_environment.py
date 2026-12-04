# SPDX-License-Identifier: Apache-2.0
"""The default candidate profile must be public, complete, and Newton-free."""

from __future__ import annotations

import csv
from pathlib import Path
import re
import unittest
from urllib.parse import urlparse


class UnifiedWanPhysEnvironmentTests(unittest.TestCase):
    def test_one_manifest_covers_runtime_build_and_metrics(self):
        path = Path(__file__).resolve().parents[1] / "offline_deps/wanphys/dependencies.tsv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        by_name = {row["name"].lower().replace("_", "-"): row for row in rows}
        self.assertEqual(len(by_name), len(rows))
        expected = {
            "warp-lang": "1.17.0",
            "warp-nn": "0.3.1",
            "mujoco": "3.12.0",
            "mujoco-warp": "3.12.0",
            "open3d-cpu": "0.19.0",
        }
        for name, version in expected.items():
            self.assertEqual(by_name[name]["version"], version)
        for name in (
            "numpy",
            "scipy",
            "trimesh",
            "pillow",
            "networkx",
            "usd-core",
            "psutil",
            "nvidia-ml-py",
            "cmake",
            "ninja",
            "pybind11",
        ):
            self.assertIn(name, by_name)
        self.assertNotIn("newton", by_name)
        self.assertIn("newton-usd-schemas", by_name)
        for row in rows:
            with self.subTest(package=row["name"]):
                self.assertEqual(urlparse(row["url"]).scheme, "https")
                self.assertIsNotNone(re.fullmatch("[a-f0-9]{64}", row["sha256"]))
                self.assertEqual(Path(row["filename"]).name, row["filename"])


if __name__ == "__main__":
    unittest.main()
