"""Prepare DAD and train/evaluate the selected anticipation model."""
import argparse
import subprocess
import sys

from prepare_dad import DATA, ROOT, prepare


def run(script, *args):
    subprocess.run([sys.executable, "-u", str(ROOT / script), *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("numeric", "visual", "both", "legacy"), default="numeric")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    archive = DATA / "features.zip"
    if not all(len(list((DATA / "batches" / part).glob("batch_*.npz"))) == n
               for part, n in (("training", 128), ("testing", 46))):
        prepare(archive if archive.exists() else None)
    if args.mode == "legacy":
        if args.device == "cuda":
            parser.error("The legacy pipeline requires CPU")
        if not (DATA / "annotation.zip").exists():
            prepare(archive if archive.exists() else None)
        for script in ("train.py", "refine.py", "fit_temporal.py", "evaluate.py"):
            run(script)
        return
    if args.mode in ("visual", "both"):
        from prepare_visual import extract_visual_memmap
        from train_anticipation import load_teachers
        extract_visual_memmap()
        try:
            load_teachers()
        except FileNotFoundError:
            import torch
            if args.device == "cpu" or not torch.cuda.is_available():
                parser.error("Training the missing LATTE folds requires CUDA")
            if not (DATA / "annotation.zip").exists():
                prepare(archive if archive.exists() else None)
            run("train_gpu.py", "--archs", "latte", "--folds", "5", "--epochs", "18")
    run("train_anticipation.py", "--mode", args.mode, "--device", args.device)


if __name__ == "__main__":
    main()
