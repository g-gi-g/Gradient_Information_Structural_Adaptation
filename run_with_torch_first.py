"""
Launcher that imports torch first (avoids DLL load issues on some Windows setups),
then runs run_mnist with the given CLI arguments.
Usage: python run_with_torch_first.py --mode adaptive --epochs 5 --device cpu
"""
import sys

# Import torch first so it loads before any other project imports
import torch  # noqa: F401

# Now run the main script (it will see sys.argv)
import run_mnist

if __name__ == "__main__":
    run_mnist.main()
