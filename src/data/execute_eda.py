"""Execute the notebook using a project-local kernelspec and the current interpreter."""

from __future__ import annotations

import json
import os
import sys

from .preprocessing import PROJECT_ROOT


def main() -> None:
    """Keep Jupyter configuration/runtime and kernel registration inside the workspace."""
    root = PROJECT_ROOT
    local = root / ".venv"
    data = local / "share/jupyter"
    for variable, suffix in [("JUPYTER_CONFIG_DIR", "jupyter_config"),
                              ("JUPYTER_RUNTIME_DIR", "jupyter_runtime"),
                              ("IPYTHONDIR", "ipython"), ("MPLCONFIGDIR", "matplotlib")]:
        folder = local / ".runtime" / suffix
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(folder)
    os.environ["JUPYTER_DATA_DIR"] = str(data)
    os.environ["JUPYTER_PATH"] = str(data)
    kernel = data / "kernels/tv1-local"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python (TV1 local .venv)", "language": "python",
    }), encoding="utf-8")
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    path = root / "notebooks/01_eda.ipynb"
    notebook = nbformat.read(path, as_version=4)
    executor = ExecutePreprocessor(timeout=600, kernel_name="tv1-local")
    executor.preprocess(notebook, resources={"metadata": {"path": str(path.parent)}})
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed and saved {path.name} using {sys.executable}")


if __name__ == "__main__":
    main()
