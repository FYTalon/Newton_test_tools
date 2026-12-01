import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import numpy as np

from newton_test_tools.diagnostics import Diagnostic, load_sample, record_samples


class SubstepWriterTests(unittest.TestCase):
    def test_reused_array_is_snapshotted_before_background_write(self):
        values = np.arange(8).reshape(2, 4)[:, ::2]
        expected = values.copy()
        reused = Event()
        save = np.savez
        record = None

        @contextmanager
        def observe(callback):
            nonlocal record
            record = callback
            yield

        def step():
            record({"values": values})
            values[:] = -1
            reused.set()

        def save_after_reuse(path, **sample):
            if path.name == "000001.npz" and not reused.wait(timeout=5):
                raise TimeoutError("sample was not handed back to the producer")
            save(path, **sample)

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            capture = Diagnostic(dict, dict, substeps=observe)
            with patch("newton_test_tools.diagnostics.np.savez", side_effect=save_after_reuse):
                record_samples(directory, capture, frames=1, substeps=1, step=step, synchronize=None)
            np.testing.assert_array_equal(load_sample(directory, 1)["values"], expected)

    def test_failure_on_last_sample_reaches_the_trial(self):
        save = np.savez
        record = None

        @contextmanager
        def observe(callback):
            nonlocal record
            record = callback
            yield

        def fail_last_write(path, **sample):
            if path.name == "000001.npz":
                raise OSError("sample disk write failed")
            save(path, **sample)

        capture = Diagnostic(dict, dict, substeps=observe)
        with TemporaryDirectory() as tmp, patch(
            "newton_test_tools.diagnostics.np.savez", side_effect=fail_last_write
        ), self.assertRaisesRegex(OSError, "sample disk write failed"):
            record_samples(Path(tmp), capture, frames=1, substeps=1, step=lambda: record({}), synchronize=None)
