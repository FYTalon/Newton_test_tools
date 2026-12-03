# SPDX-License-Identifier: Apache-2.0
"""Open the benchmark's sealed Newton example and its local assets."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

_SCENES = {
    "basic_shapes": "example_01_basic_shapes",
    "basic_conveyor": "example_02_conveyor",
    "nut_bolt_hydro": "example_03_nut_bolt",
    "basic_shapes_100k": "example_04_basic_shapes_100k",
    "basic_pendulum": "example_05_pendulum",
    "robot_g1": "example_06_robot_g1",
    "robot_anymal_c_walk": "example_07_anymal_c_walk",
    "anymal_c_walk_100k": "example_08_anymal_c_walk_5560",
    "implicit_mpm_dam_break": "example_09_water_dam_break",
    "implicit_mpm_water_dam_single_box": "example_10_water_cube",
}


@contextmanager
def sealed_scene(case_id: str) -> Iterator[Path]:
    archive = Path(__file__).resolve().parents[2] / "examples" / "newton-scenes.zip"
    with TemporaryDirectory(prefix="newton-scenes-") as directory:
        with ZipFile(archive) as scenes:
            scenes.extractall(directory)
        root = Path(directory) / "newton"
        with patch.object(sys, "path", [str(root), *sys.path]):
            yield root / (_SCENES[case_id] + ".py")
