"""Start this checkout, including worker children, without shell path exports."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent


def main() -> int:
    paths = [str(ROOT / "src"), str(ROOT)]
    sys.path[:0] = paths
    inherited = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + ([inherited] if inherited else []))
    os.environ["NEWTON_TEST_TOOLS_ROOT"] = str(ROOT)
    os.chdir(ROOT)
    from newton_test_tools.cli import main as cli

    return cli()


if __name__ == "__main__":
    raise SystemExit(main())
