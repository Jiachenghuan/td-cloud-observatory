"""Run the selected project model on a preprocessed, reference-free IR sample.

This entry point consumes the project's exact 22-channel feature tensor. It is
not a generic image predictor. No radar labels, microwave observations, teacher
predictions or reference coverage mask are read at inference time.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'research/final_round_20261112/execution'))
from shared_model import SharedGprof, rotate_geometry


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checkpoint_path(entry, manifest_path):
    # Portable manifests use project-relative paths. Original evidence manifests
    # can still use absolute paths, but the content hash is mandatory in either case.
    name = entry.get('checkpoint_relative', entry.get('checkpoint'))
    if not name:
        raise ValueError('Model manifest entry has no checkpoint path')
    path = Path(name)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(path)
    expected = entry['checkpoint_sha256']
    if sha(path) != expected:
        raise ValueError(f'Checkpoint integrity mismatch: {path}')
    return path


@torch.inference_mode()
def predict_one(net, tensor, tta):
    accumulated = None
    transforms = [(k, flip) for k in range(4) for flip in (False, True)] if tta else [(0, False)]
    for k, flip in transforms:
        transformed = rotate_geometry(tensor, k, flip)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=tensor.is_cuda):
            logits = net(transformed, return_fine=True)
        probability = logits.softmax(1)
        if flip:
            probability = probability.flip(-1)
        probability = torch.rot90(probability, -k, (-2, -1))
        accumulated = probability if accumulated is None else accumulated + probability
    return accumulated / len(transforms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='NPZ containing X with shape [22,528,528] or [N,22,528,528]')
    parser.add_argument('--manifest', type=Path, default=HERE / 'execution/ADOPTED_MODEL_MANIFEST.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--save-fine', action='store_true', help='Also retain the internal 4 km probability grid; it is not independently resolved reference truth')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.npz':
        raise ValueError('Output filename must end in .npz')
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError('Choose a new output path to preserve existing predictions')
    torch.set_num_threads(args.threads)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto':
        device = 'cpu'
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    entries = manifest['models']
    if not entries:
        raise ValueError('Model manifest must contain at least one checkpoint')
    choice = manifest.get('choice', manifest.get('final_model_choice', {}))
    if choice.get('tta') not in ('tta', 'identity'):
        raise ValueError('Manifest must explicitly specify tta or identity')
    tta = choice['tta'] == 'tta'
    with np.load(args.input, allow_pickle=False) as archive:
        x = archive['X'].astype(np.float32)
    if x.ndim == 3:
        x = x[None]
    if x.ndim != 4 or tuple(x.shape[1:]) != (22, 528, 528) or not np.isfinite(x).all():
        raise ValueError('Input must be finite [N,22,528,528] project features')
    paths = [checkpoint_path(entry, args.manifest) for entry in entries]
    weights = np.asarray([entry.get('weight', 1 / len(entries)) for entry in entries], dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1, atol=1e-8):
        raise ValueError('Model weights must form a probability simplex')
    result = np.zeros((len(x), 4, 65, 65), dtype=np.float32)
    fine = np.zeros((len(x), 4, 260, 260), dtype=np.float32) if args.save_fine else None
    started = time.perf_counter()
    for entry, path, weight in zip(entries, paths, weights):
        net = SharedGprof().to(device).eval()
        state = torch.load(path, map_location='cpu', weights_only=True)
        net.load_state_dict(state['model'], strict=True)
        for index in range(len(x)):
            tensor = torch.from_numpy(x[index:index + 1]).to(device)
            probability = predict_one(net, tensor, tta)
            result[index] += float(weight) * F.avg_pool2d(probability, 4)[0].cpu().numpy()
            if fine is not None:
                fine[index] += float(weight) * probability[0].cpu().numpy()
        del net
    np.testing.assert_allclose(result.sum(1), 1, atol=3e-6, rtol=0)
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise ValueError('Invalid predicted probability')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(probability=result, class_order=np.array([0, 1, 2, 4]), cell_km=np.array(16))
    if fine is not None:
        payload['internal_fine_probability'] = fine
    np.savez_compressed(args.output, **payload)
    receipt = dict(
        status='COMPLETE_IR_ONLY_INFERENCE', samples=len(x), device=device,
        seconds=time.perf_counter() - started, tta=choice['tta'],
        input_sha256=sha(args.input), manifest_sha256=sha(args.manifest),
        checkpoint_sha256=[sha(path) for path in paths], output_sha256=sha(args.output),
        reference_or_microwave_inputs_used=False,
        output='Four-class area composition on the 16 km full-cell grid',
        scope='The output grid is not a reference coverage mask; external accuracy was measured only on eligible reference support.'
    )
    args.output.with_suffix('.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
