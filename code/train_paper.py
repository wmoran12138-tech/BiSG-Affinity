"""Run the paper's main-model training recipe with a fresh output directory."""
import argparse
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pairs, features, output = (path.resolve() for path in (args.pairs, args.features, args.output))
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('Choose a new or empty training output directory')

    import torch

    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    source = Path(__file__).resolve().parent
    os.chdir(source)  # The frozen trainer records hashes relative to its working directory.
    sys.argv = ['ordinary_cached_train.py', '--pairs', str(pairs), '--features', str(features),
                '--output', str(output), '--epochs', '150', '--patience', '0',
                '--micro-batch', '16', '--seed', '42', '--device', 'cuda']
    runpy.run_path('ordinary_cached_train.py', run_name='__main__')


if __name__ == '__main__':
    main()
