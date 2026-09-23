"""SAM 3.1 integration. Missing weights fail explicitly; no surrogate masks.

Uses the official multiplex predictor on the seven observed frames, seeded at T.
This adapter never reads annotations or parses coordinates from input filenames.
"""
import argparse
import gc
import hashlib
import inspect
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from .common import ROOT, read_json, save_json, iou


class Sam31Unavailable(RuntimeError):
    pass


def preserve_first_frame_outputs(model):
    """Compatibility fix for the official uncached-frame early return."""
    original_merge = model._build_sam2_output
    def merge_first_frame(inference_state, frame_idx, refined_obj_id_to_mask=None):
        if refined_obj_id_to_mask is not None:
            inference_state['cached_frame_outputs'].setdefault(frame_idx, {})
        return original_merge(inference_state, frame_idx, refined_obj_id_to_mask)
    model._build_sam2_output = merge_first_frame


def checkpoint_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_inputs(sequence, proposals):
    if sequence.shape != (7, 640, 640) or not np.isfinite(sequence).all() or sequence.min() < 0 or sequence.max() > 1:
        raise ValueError('Expected finite float sequence (7,640,640), [T,T-1h,...,T-6h], range [0,1]')
    if len(proposals) > 5:
        raise ValueError('At most five proposals are allowed')
    for p in proposals:
        b = p['box']
        if len(b) != 4 or not np.isfinite(b).all() or not (0 <= b[0] < b[2] <= 640 and 0 <= b[1] < b[3] <= 640):
            raise ValueError('Invalid XYXY proposal')


def normalized_box(box):
    x0, y0, x1, y1 = box
    return [x0 / 640, y0 / 640, (x1 - x0) / 640, (y1 - y0) / 640]


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def choose_object(outputs, proposal_box):
    """Associate a visual-prompt result with a proposal using prediction geometry only."""
    masks = as_numpy(outputs.get('out_binary_masks', np.empty((0, 640, 640), dtype=bool)))
    ids = as_numpy(outputs.get('out_obj_ids', []))
    if len(masks) != len(ids):
        raise ValueError('SAM returned inconsistent object/mask counts')
    choices = []
    for obj_id, mask in zip(ids, masks):
        mask = mask.squeeze()
        if mask.shape != (640, 640):
            raise ValueError(f'Unexpected SAM output shape: {mask.shape}')
        b = mask_box(mask)
        if b is not None and iou(b, proposal_box) > 0:
            choices.append((iou(b, proposal_box), int(obj_id), mask.astype(bool)))
    return max(choices, key=lambda x: (x[0], -x[1])) if choices else None


class Sam31Segmenter:
    def __init__(self, checkpoint, source=None):
        self.checkpoint = Path(checkpoint)
        self.source = Path(source or ROOT / '.tools/sam3')
        if not self.checkpoint.is_file():
            raise Sam31Unavailable('Official SAM 3.1 checkpoint missing. Authorize facebook/sam3.1, then run scripts/download_sam31.py. No substitute mask is produced.')
        if self.checkpoint.stat().st_size < 1_000_000:
            raise Sam31Unavailable('Checkpoint is too small to be a valid SAM 3.1 model')
        if not (self.source / 'sam3/model_builder.py').exists():
            raise Sam31Unavailable('Official SAM 3 source is missing')
        sys.path.insert(0, str(self.source))
        try:
            import torch
            from sam3.model_builder import build_sam3_predictor
        except ImportError as e:
            raise Sam31Unavailable(f'SAM 3.1 runtime dependency unavailable: {e.name}') from e
        if not torch.cuda.is_available():
            raise Sam31Unavailable('SAM 3.1 runtime requires an available CUDA GPU')
        self.compatibility = []
        if not torch.backends.cuda.is_flash_attention_available():
            # Windows PyTorch has no built-in FlashAttention. Keep the identical
            # official attention equations and allow its supported SDP kernels.
            from sam3.model import decoder
            from torch.nn.attention import sdpa_kernel, SDPBackend
            decoder.sdpa_kernel = lambda _: sdpa_kernel([
                SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
            self.compatibility.append('SDPA: allow cuDNN/efficient/math because this PyTorch build lacks FlashAttention')
        self.sha256 = checkpoint_hash(self.checkpoint)
        self.source_commit = subprocess.check_output(['git', '-C', str(self.source), 'rev-parse', 'HEAD'], text=True).strip()
        # The shared bucket size is part of the official architecture; do not shrink it to 5.
        self.predictor = build_sam3_predictor(checkpoint_path=str(self.checkpoint), version='sam3.1',
                                             max_num_objects=5, multiplex_count=16, use_fa3=False,
                                             use_rope_real=False, compile=False, warm_up=False,
                                             async_loading_frames=False)
        # Upstream base predictor unconditionally forwards a keyword absent from
        # the multiplex init_state signature at pinned commit 2345a4a. Drop only
        # the unsupported false default; never silently promise CPU state offload.
        original_init = self.predictor.model.init_state
        if 'offload_state_to_cpu' not in inspect.signature(original_init).parameters:
            def compatible_init(*args, offload_state_to_cpu=False, **kwargs):
                if offload_state_to_cpu:
                    raise ValueError('Official multiplex tracker cannot offload its state to CPU')
                return original_init(*args, **kwargs)
            self.predictor.model.init_state = compatible_init
            self.compatibility.append('Drop unsupported offload_state_to_cpu=False from upstream session init')
        # At this pinned release, _build_sam2_output returns {} on an uncached
        # frame BEFORE merging the newly predicted instance masks. Consequently
        # the first object and all first-visit propagated frames are discarded.
        # Initialize the empty cache, then use the unchanged official merge.
        preserve_first_frame_outputs(self.predictor.model)
        self.compatibility.append('Initialize uncached frame before official refined-mask merge; prevents first-result loss')

    def segment(self, sequence, proposals, mode='tracking'):
        import torch
        validate_inputs(sequence, proposals)
        if mode not in ('framewise', 'tracking'):
            raise ValueError(mode)
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        # Actual observed history only; oldest first, with current time at frame index 6.
        frames = [Image.fromarray((a * 255).astype(np.uint8)).convert('RGB') for a in sequence[::-1]]
        masks = np.zeros((len(proposals), 7, 640, 640), dtype=bool)
        records = []
        if mode == 'framewise':
            # One geographical prompt per candidate applied independently to the
            # seven observations. Hourly cloud changes need not be valid video
            # tracks. This is single-prompt segmentation, not label reconstruction.
            for t, frame in enumerate(frames):
                if not proposals:
                    break
                session = self.predictor.handle_request(dict(type='start_session', resource_path=[frame],
                           offload_video_to_cpu=True))['session_id']
                try:
                    for index, proposal in enumerate(proposals):
                        x0, y0, x1, y1 = proposal['box']
                        response = self.predictor.handle_request(dict(type='add_prompt', session_id=session, frame_index=0,
                            points=[[x0/640, y0/640], [x1/640, y1/640]], point_labels=[2, 3],
                            obj_id=index+1, rel_coordinates=True))
                        # Keep each prompt's own result. Subsequent prompt
                        # postprocessing may suppress overlaps with other objects.
                        outputs = response['outputs']
                        for ident, mask in zip(as_numpy(outputs['out_obj_ids']), as_numpy(outputs['out_binary_masks'])):
                            if int(ident) == index+1:
                                masks[index, 6-t] = mask.squeeze().astype(bool)
                finally:
                    self.predictor.handle_request(dict(type='close_session', session_id=session, run_gc_collect=False))
            records = [dict(proposal=i, object_id=i+1, status='predicted_candidate_mask',
                            areas=[int(a.sum()) for a in ms]) for i,ms in enumerate(masks)]
        if proposals and mode == 'tracking':
            session = self.predictor.handle_request(dict(type='start_session', resource_path=frames,
                       offload_video_to_cpu=True))['session_id']
            try:
                # Official prompt encoder labels 2/3 are the two box corners.
                # Use instance prompts so all five candidates keep independent IDs.
                for index, proposal in enumerate(proposals):
                    x0, y0, x1, y1 = proposal['box']
                    first = self.predictor.handle_request(dict(type='add_prompt', session_id=session, frame_index=6,
                            points=[[x0/640, y0/640], [x1/640, y1/640]], point_labels=[2, 3],
                            obj_id=index+1, rel_coordinates=True))
                    outputs = first['outputs']
                    for ident, mask in zip(as_numpy(outputs['out_obj_ids']), as_numpy(outputs['out_binary_masks'])):
                        masks[int(ident)-1, 0] = mask.squeeze().astype(bool)
                for response in self.predictor.handle_stream_request(dict(type='propagate_in_video', session_id=session,
                        propagation_direction='backward', start_frame_index=6, max_frame_num_to_track=7,
                        force_tracker_propagation=True, evict_cached_frame_outputs=True)):
                    frame = int(response['frame_index'])
                    if not 0 <= frame <= 6:
                        raise ValueError('SAM returned a frame outside observed history')
                    outputs = response['outputs']
                    for ident, mask in zip(as_numpy(outputs['out_obj_ids']), as_numpy(outputs['out_binary_masks'])):
                        if 1 <= int(ident) <= len(proposals):
                            masks[int(ident)-1, 6-frame] = mask.squeeze().astype(bool)
                for index, proposal in enumerate(proposals):
                    records.append(dict(proposal=index, status='predicted_candidate_mask', object_id=index+1,
                                        areas=[int(mask.sum()) for mask in masks[index]]))
            finally:
                self.predictor.handle_request(dict(type='close_session', session_id=session))
                gc.collect()
                torch.cuda.empty_cache()
        return masks, dict(model='SAM 3.1 multiplex', checkpoint_sha256=self.sha256, source_commit=self.source_commit,
                           prompt='instance box corners (official labels 2/3); shared multiplex session', history_order='T,T-1h,...,T-6h',
                           truth_reconstruction=False, ground_truth_masks=False, records=records,
                           compatibility=self.compatibility,
                           mode=mode, state_offload_to_cpu=False, image_size=1008,
                           seconds=time.perf_counter()-start,
                           peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)


def region_features(sequence, masks):
    """Non-destructive mask descriptors; raw-image features remain a separate branch.

    Output follows oldest-first temporal ordering, like DINO forecast features.
    Empty masks have an explicit presence=0 feature, never fabricated pixel evidence.
    """
    if masks.ndim != 4 or masks.shape[1:] != sequence.shape or masks.dtype != np.bool_:
        raise ValueError('Expected boolean masks [N,7,H,W] matching the image sequence')
    output = np.zeros((len(masks), 7, 8), dtype=np.float32)
    for i, mask_sequence in enumerate(masks):
        for t, mask in enumerate(mask_sequence):
            ys, xs = np.nonzero(mask)
            if len(xs):
                intensities = sequence[t][mask]
                output[i, 6-t] = [1., len(xs)/mask.size, xs.mean()/640, ys.mean()/640,
                                  xs.std()/640, ys.std()/640, intensities.mean(), intensities.std()]
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sequence', required=True)
    p.add_argument('--proposals', required=True, help='JSON list or object with predictions list, box XYXY')
    p.add_argument('--checkpoint', default='weights/sam3.1/sam3.1_multiplex.pt')
    p.add_argument('--mode', choices=['tracking', 'framewise'], default='tracking')
    p.add_argument('--output', default='runs/pre_reconstruction/segmentation')
    args = p.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    sequence = np.load(args.sequence, allow_pickle=False)
    proposals = read_json(args.proposals)
    proposals = proposals.get('predictions', proposals) if isinstance(proposals, dict) else proposals
    validate_inputs(sequence, proposals)
    if (out / 'masks.npz').exists():
        raise FileExistsError('Refusing to overwrite existing segmentation')
    if not proposals:
        # A detector may legitimately return no candidates. Skip loading the
        # segmenter and never describe an empty result as a model forward pass.
        masks = np.zeros((0,7,640,640),dtype=bool)
        np.savez_compressed(out/'masks.npz',masks=masks,region_features=region_features(sequence,masks))
        checkpoint=ROOT/args.checkpoint
        save_json(out/'status.json',dict(status='completed_empty_candidates',actual_segmentation_verified=False,
            model='SAM 3.1 multiplex',checkpoint_sha256=checkpoint_hash(checkpoint) if checkpoint.is_file() else None,
            records=[],truth_reconstruction=False,ground_truth_masks=False,seconds=0.,peak_reserved_gib=0.,
            note='No proposals: segmentation model was not loaded or executed.'))
        return
    try:
        engine = Sam31Segmenter(ROOT / args.checkpoint)
        masks, metadata = engine.segment(sequence, proposals, args.mode)
    except Sam31Unavailable as e:
        save_json(out / 'status.json', dict(status='blocked_missing_sam31_dependency', message=str(e), actual_segmentation_verified=False))
        raise SystemExit(str(e))
    np.savez_compressed(out / 'masks.npz', masks=masks, region_features=region_features(sequence, masks))
    save_json(out / 'status.json', dict(status='completed_inference' if proposals else 'completed_empty_candidates',
              actual_segmentation_verified=bool(proposals), **metadata))


if __name__ == '__main__':
    main()
