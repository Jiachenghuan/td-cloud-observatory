"""Verify the sample or all original 6-hour sequences by saved SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true', help='Require every train/val/test sequence')
    args = parser.parse_args()
    dataset = json.loads((ROOT/'data/sequence_sha256.json').read_text(encoding='utf-8'))
    manifest = json.loads((ROOT/'artifacts/manifest.json').read_text(encoding='utf-8'))
    assert dataset['manifest_fingerprint'] == manifest['fingerprint']
    samples = dataset['files'] if args.full else dataset['files'][:1]
    if not args.full:
        samples = [r for r in dataset['files'] if r['split'] == 'test'][:1]
    for row in samples:
        path = ROOT/row['path']
        if not path.is_file():
            raise FileNotFoundError(f'{path} is missing. Copy the full 6-hour dataset from the original project workspace.')
        if path.stat().st_size != row['bytes']:
            raise ValueError(f'Byte count mismatch: {path}')
        with path.open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != row['sha256']:
                raise ValueError(f'SHA-256 mismatch: {path}')
        sequence = np.load(path, mmap_mode='r', allow_pickle=False)
        if sequence.shape != (7, 640, 640) or sequence.dtype != np.float32:
            raise ValueError(f'Invalid sequence format: {path}')
    print(f'PASS: {len(samples)} / {len(dataset["files"])} exact sequences; {"full dataset" if args.full else "bundled test sample"}.')


if __name__ == '__main__':
    main()
