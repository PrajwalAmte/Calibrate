"""Written to a temporary directory by ``calibrate run`` and put first on
PYTHONPATH, so every Python process of the job loads the instrumentation."""

import os as _os
import sys as _sys

try:
    from calibrate_hook import _auto

    _auto.install()
except Exception as _e:  # instrumentation must never stop a job starting
    _sys.stderr.write(f"[calibrate] automatic instrumentation is unavailable: {_e}\n")


def _run_shadowed_sitecustomize():
    """This file hides any other sitecustomize (Debian ships one); run it too."""
    import importlib.machinery
    import importlib.util

    here = _os.path.dirname(_os.path.abspath(__file__))
    rest = [p for p in _sys.path if _os.path.abspath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.loader is not None:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


_run_shadowed_sitecustomize()
