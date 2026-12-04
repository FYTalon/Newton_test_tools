"""Check bounded runtime bindings without changing the machine's thread policy."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("runtime_setup", Path(__file__).resolve().parents[1] / "setup.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class TestRuntimeBindings(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prefix = self.root / "env"
        self.source = self.root / "source"
        self.tools = self.root / "tools"
        for path in (self.prefix / "build", self.source / "assets", self.tools / "src/newton_test_tools"):
            path.mkdir(parents=True)
        (self.tools / "run.py").touch()
        (self.tools / "src/newton_test_tools/cli.py").touch()
        runtime.write_json(self.source / "runtime.json", {"asset_path": "assets"})
        runtime.write_json(self.prefix / "evaluation-environment.json", {
            "format": runtime.FORMAT, "configured": True,
            "submission_manifest": "../source/runtime.json", "tools_root": "../tools",
            "native_manifest": "build/native-runtime.json",
        })
        self.library = self.prefix / "build/libtest.so"
        self.library.write_bytes(b"non-executable test fixture")
        self.raw = {
            "format": "sim-bench-native-runtime-v1",
            "artifacts": [{"path": str(self.library), "sha256": runtime.sha256(self.library)}],
            "environment": {"TEST_ENGINE_LIBRARY": "${BUILD}/libtest.so"},
            "cache_files": [{
                "source": "libtest.so", "destination": "host/libtest.so", "sha256": runtime.sha256(self.library),
            }],
        }
        self.native = runtime._install_native(self.prefix, self.source, self.raw)
        runtime.write_json(self.prefix / "build/native-runtime.json", self.native)
        restore = patch.object(sys, "path", list(sys.path))
        restore.start()
        self.addCleanup(restore.stop)

    def test_inherits_both_present_and_unset_thread_settings(self):
        for values in ({}, {"OMP_NUM_THREADS": "7", "OPENBLAS_NUM_THREADS": "5"}):
            with self.subTest(values=values), patch.dict(os.environ, values, clear=True):
                runtime.bootstrap(self.prefix)
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    self.assertEqual(os.environ.get(key), values.get(key))
                for key in ("WARP_CACHE_PATH", "CUDA_CACHE_PATH", "MPLCONFIGDIR", "MPLBACKEND"):
                    self.assertNotIn(key, os.environ)
                self.assertEqual(os.environ["TEST_ENGINE_LIBRARY"], str(self.library))

    def test_rejects_arbitrary_environment_keys(self):
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PATH", "FAST_MATH"):
            with self.subTest(key=key):
                raw = {**self.raw, "environment": {key: "${BUILD}/libtest.so"}}
                with self.assertRaises(ValueError):
                    runtime._install_native(self.prefix, self.source, raw)

    def test_startup_does_not_restore_deleted_native_cache(self):
        destination = self.prefix / "cache/host/libtest.so"
        destination.unlink()
        with self.assertRaises(ValueError):
            runtime.bootstrap(self.prefix)
        self.assertFalse(destination.exists())

    def test_rejects_modified_native_binary(self):
        self.library.write_bytes(b"modified after compilation")
        with self.assertRaises(ValueError):
            runtime.bootstrap(self.prefix)

    def test_normalized_manifest_has_no_generic_injection(self):
        self.assertNotIn("environment", self.native)
        self.assertNotIn("cache_files", self.native)
        self.assertEqual(self.native["format"], runtime.NATIVE_FORMAT)
        self.assertEqual(set(self.native["libraries"]), {"TEST_ENGINE_LIBRARY"})

    def test_deployment_record_is_shared_without_assigning_threads(self):
        path = Path(__file__).resolve().parents[3] / "adapters/wanphys/deployment.py"
        module_spec = importlib.util.spec_from_file_location("deployment_record", path)
        deployment = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(deployment)
        capture = self.root / "capture"
        capture.mkdir()
        (capture / "run.json").write_text("{}")
        outputs = [capture / "cases" / case / "accuracy/candidate" for case in ("a", "b")]
        for output in outputs:
            output.mkdir(parents=True)
        with patch.object(sys, "prefix", str(self.prefix)), patch.dict(os.environ, {}, clear=True):
            first = deployment.capture_deployment(outputs[0])
            second = deployment.capture_deployment(outputs[1])
            self.assertEqual(first["sha256"], second["sha256"])
            self.assertEqual(dict(os.environ), {})
        records = list(capture.rglob("wanphys.json"))
        self.assertEqual(len(records), 1)
        data = json.loads(records[0].read_text())
        self.assertIsNone(data["environment"]["OMP_NUM_THREADS"])
        self.assertIsNone(data["environment"]["OPENBLAS_NUM_THREADS"])

    def test_migration_removes_newton_from_manifest_and_install_lock(self):
        site = self.prefix / "lib/python3.11/site-packages"
        site.mkdir(parents=True)
        manifest = self.prefix / "dependencies.tsv"
        manifest.write_text(
            "name\tversion\tfilename\tsha256\turl\n"
            + "newton\t1.6.0\tnewton.whl\t" + "0" * 64 + "\t\n"
            + "numpy\t2.4.6\tnumpy.whl\t" + "1" * 64 + "\t\n"
        )
        lock = self.prefix / "requirements.lock"
        lock.write_text("newton==1.6.0\nnumpy==2.4.6\n")
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "7", "OPENBLAS_NUM_THREADS": "5"}, clear=True):
            runtime._install_manager(self.prefix)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "7")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "5")
        self.assertEqual([row["name"] for row in runtime.load_inputs(manifest)], ["numpy"])
        self.assertNotIn("newton", lock.read_text())
        self.assertIn("numpy==2.4.6 --hash=sha256:" + "1" * 64, lock.read_text())


if __name__ == "__main__":
    unittest.main()
