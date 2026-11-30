"""Reproduce the complete competition experiment with Python 3.14 on CPU.

Install: python -m pip install -r requirements.txt
Run: python run_pipeline.py
Infer: python predict.py --input data/batches/testing/batch_001.npz --index 0
"""
import os
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    env = {**os.environ, "OMP_NUM_THREADS":"4", "MKL_NUM_THREADS":"4", "OPENBLAS_NUM_THREADS":"2"}
    for script in ("prepare_dad.py", "train.py", "refine.py", "fit_temporal.py", "evaluate.py"):
        print(f"Running {script}",flush=True)
        subprocess.run([sys.executable,"-u",str(root/script)],cwd=root,env=env,check=True)


if __name__ == "__main__":
    main()
