"""Environment diagnostic utility for Human Environmental Cardiotoxome (local or cloud GPU)."""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys

REQUIRED_PKGS = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("yaml", "pyyaml"),
    ("pyarrow", "pyarrow"),
    ("requests", "requests"),
    ("rdkit", "rdkit"),
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
    ("tdc", "PyTDC"),
    ("torch", "torch"),
    ("chemprop", "chemprop"),
    ("shap", "shap"),
    ("mapie", "mapie"),
]


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"OS: {platform.platform()}")
    print("\n--- Python Packages ---")
    for mod_name, label in REQUIRED_PKGS:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]      {label:<18} {ver}")
        except ImportError:
            print(f"  [MISSING] {label:<18}")

    print("\n--- GPU / CUDA ---")
    try:
        import torch

        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU device: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  torch not installed (cannot probe CUDA)")

    print("\n--- External Tools (Stage 2 & Stage 4) ---")
    for binary in ["java", "Rscript", "obabel"]:
        loc = shutil.which(binary)
        print(f"  {binary:<10}: {loc if loc else 'NOT FOUND in PATH'}")

    if shutil.which("Rscript"):
        res = subprocess.run(
            ["Rscript", "-e", "cat(requireNamespace('httk', quietly=TRUE))"],
            capture_output=True,
            text=True,
        )
        print(f"  R httk pkg : {res.stdout.strip() or res.stderr.strip()}")


if __name__ == "__main__":
    main()
