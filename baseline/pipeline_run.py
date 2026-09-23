"""Pixel-only, sequential GPU pipeline with explicit SAM 3.1 availability."""
import argparse
import gc
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .common import ROOT, read_json, save_json, seed_all
from .features import Encoder, crop_sequence, resolve_local_model
from .forecast import load_head, probabilities
from .forecast_regularized import predict_from_state
from .proposal_detector import ProposalDetector, file_sha256
from .sam31_adapter import validate_inputs


class ForecastEngine:
    def __init__(self, head_path):
        self.path = Path(head_path)
        self.is_linear = self.path.suffix == '.json'
        if self.is_linear:
            self.config = read_json(self.path)
            self.model = None
        else:
            self.model, self.config = load_head(self.path)
        self.signature = self.config['feature_signature']
        model_path = resolve_local_model(self.signature['model'], self.signature['model_files_sha256'])
        self.encoder = Encoder(model_path, self.signature['size'])
        if self.encoder.hashes != self.signature['model_files_sha256']:
            raise ValueError('Visual encoder weights changed since head training')
        if self.encoder.commit != self.config['feature_model_commit']:
            raise ValueError('Encoder/head provenance mismatch')

    def predict(self, sequence, proposals, region_features=None):
        validate_inputs(sequence, proposals)
        if not proposals:
            return []
        features = []
        for p in proposals:
            b = p['box']
            crop = crop_sequence(sequence, ((b[0]+b[2])/2, (b[1]+b[3])/2),
                                 self.signature['crop_size'], self.signature['size'])
            features.append(self.encoder.encode(crop).half())
        x = torch.stack(features)
        if self.config.get('use_region_features'):
            if region_features is None or region_features.shape != (len(proposals), 7, 8):
                raise ValueError('This head requires actual SAM 3.1 region features')
            x = torch.cat([x.float(), torch.from_numpy(region_features).float()], dim=-1)
        p = predict_from_state(self.config, x) if self.is_linear else probabilities(
            self.model, x, self.config['mean'], self.config['std'])
        return [dict(**proposal, probability=float(prob),
                     predicted_label=int(prob >= self.config['threshold'])) for proposal, prob in zip(proposals, p)]

    def close(self):
        self.encoder = None
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()


def run(sequence_path, recipe_path, output_path, mode='coverage', with_sam=False):
    seed_all(42)
    recipe = read_json(recipe_path)
    with_sam = with_sam or recipe.get('segmentation', {}).get('required_for_this_head', False)
    # No dataset manifest, target table or filename-derived metadata is read here.
    sequence = np.load(sequence_path, allow_pickle=False)
    validate_inputs(sequence, [])
    detector_recipe = ROOT / recipe['proposal_recipe']
    head = ROOT / recipe['head']
    if file_sha256(detector_recipe) != recipe['proposal_recipe_sha256'] or file_sha256(head) != recipe['head_sha256']:
        raise ValueError('Locked pipeline files changed')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError('Refusing to overwrite an existing inference result')
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    detector = ProposalDetector(detector_recipe)
    detected = detector.predict(sequence)
    threshold = recipe['balanced_detection_threshold'] if mode == 'balanced' else recipe['coverage_detection_threshold']
    proposals = [p for p in detected if p['score'] >= threshold]
    detection_seconds = time.perf_counter() - start
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    mask_status = dict(status='not_requested', model='SAM 3.1', actual_inference_verified=False,
                       message='This run uses the image-only forecast branch.')
    region = None
    if with_sam:
        checkpoint = ROOT / recipe['segmentation']['checkpoint']
        if not checkpoint.exists():
            raise FileNotFoundError('Requested official SAM 3.1 checkpoint is missing')
        else:
            expected_checkpoint = recipe['segmentation'].get('checkpoint_sha256')
            if expected_checkpoint and file_sha256(checkpoint) != expected_checkpoint:
                raise ValueError('SAM checkpoint changed since pipeline configuration was locked')
            sam_dir = output_path.parent / (output_path.stem + '_sam31')
            sam_dir.mkdir(exist_ok=True)
            proposal_file = sam_dir / 'proposals.json'
            save_json(proposal_file, proposals)
            process = subprocess.run([str(ROOT / '.venv-sam31/Scripts/python.exe'), '-m', 'baseline.sam31_adapter',
                        '--sequence', str(Path(sequence_path).resolve()), '--proposals', str(proposal_file.resolve()),
                        '--checkpoint', str(checkpoint), '--output', str(sam_dir.resolve())], cwd=ROOT,
                        capture_output=True, text=True, encoding='utf-8', errors='replace')
            (sam_dir / 'run.log').write_text(process.stdout + process.stderr, encoding='utf-8')
            if process.returncode != 0:
                raise RuntimeError(f'SAM 3.1 execution failed; inspect {sam_dir / "run.log"}')
            mask_status = read_json(sam_dir / 'status.json')
            if expected_checkpoint and mask_status['checkpoint_sha256'] != expected_checkpoint:
                raise ValueError('SAM subprocess provenance differs from the locked checkpoint')
            region = np.load(sam_dir / 'masks.npz', allow_pickle=False)['region_features']
            mask_status['artifact_directory'] = str(sam_dir)
    before_forecast = time.perf_counter()
    forecaster = ForecastEngine(head)
    predictions = forecaster.predict(sequence, proposals, region)
    forecast_uses_masks = bool(forecaster.config.get('use_region_features', False))
    forecaster.close()
    torch.cuda.synchronize()
    result = dict(version=1, sequence_sha256=file_sha256(Path(sequence_path)),
                  recipe=str(Path(recipe_path).resolve()), recipe_sha256=file_sha256(Path(recipe_path)),
                  mode=mode, predictions=predictions, max_proposals=5,
                  detection_threshold=threshold, forecast_threshold=recipe['forecast_threshold'],
                  segmentation=mask_status, forecast_uses_masks=forecast_uses_masks,
                  truth_reconstruction=False, annotations_supplied=False,
                  timing=dict(total_seconds=time.perf_counter()-start, detection_seconds=detection_seconds,
                              forecast_seconds=time.perf_counter()-before_forecast),
                  peak_reserved_gib=max(torch.cuda.max_memory_reserved()/2**30,
                                        mask_status.get('peak_reserved_gib', 0.)),
                  note='Detection scores are not calibrated existence probabilities. Forecast scores are conditional on a candidate representing a TD.')
    save_json(output_path, result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sequence', required=True)
    p.add_argument('--recipe', default='runs/pre_reconstruction/locked_pipeline.json')
    p.add_argument('--mode', choices=['coverage', 'balanced'], default='coverage')
    p.add_argument('--with-sam', action='store_true')
    p.add_argument('--output', default='runs/pre_reconstruction/inference/prediction.json')
    args = p.parse_args()
    result = run(args.sequence, ROOT/args.recipe, ROOT/args.output, args.mode, args.with_sam)
    print({k:v for k,v in result.items() if k not in ('predictions','segmentation')})


if __name__ == '__main__':
    main()
