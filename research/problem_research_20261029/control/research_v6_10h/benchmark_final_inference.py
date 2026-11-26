"""Measure actual frozen-model inference after all training has finished."""
from pathlib import Path
import argparse, json, time, hashlib, subprocess, sys
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'inference_benchmark_v1'


def one(name):
    import torch
    import train_expanded as train
    import expanded_data as data
    lock = json.loads((HERE / 'CONFIRMATION_LOCK.json').read_text())
    folder = Path(lock['records'][name]['path'])
    checkpoint = torch.load(folder / 'FINAL_MODEL.pt', map_location='cpu', weights_only=False)
    args = argparse.Namespace(**checkpoint['args'])
    manifest = json.loads(Path(lock['prediction_membership']).read_text())
    pid = json.loads((HERE / 'FIXED_FRESH_EXAMPLES.json').read_text())['pass_ids'][0]
    row = next(q for q in manifest['external_features_only'] if q['pass_id'] == pid)
    assert not row['labels_read'] and 'target_file' not in row
    with np.load(row['input_file']) as z:
        raw = data.transform(data.select_input(z, args.mode), train.input_kind(args), z['geometry'])
        xy = z['xy'].copy()
    net = train.factory(args, raw.shape[0]).cuda().eval()
    net.load_state_dict(checkpoint['model'])
    x = torch.tensor(raw[None].astype(np.float32), device='cuda')
    selected_tta = lock['records'][name]['selected_tta']

    def predict(tta):
        values = []
        for k, flip in ([(k, f) for k in range(4) for f in [False, True]] if tta else [(0, False)]):
            p = net(train.augment(x, k, flip, args) if tta else x)
            if flip: p = p.flip(-1)
            if k: p = torch.rot90(p, -k, (-2, -1))
            values.append(p.float())
        return torch.stack(values).mean(0)

    measurements = {}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for tta in [False, True]:
            for _ in range(8): predict(tta)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(40):
                start = time.perf_counter(); pred = predict(tta); torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - start))
            measurements['eight_view' if tta else 'one_view'] = dict(
                repetitions=len(times), median_ms=float(np.median(times)),
                p10_ms=float(np.quantile(times, .1)), p90_ms=float(np.quantile(times, .9)),
                peak_allocated_MiB=torch.cuda.max_memory_allocated() / 1024**2)
        predicted = predict(selected_tta).cpu().numpy()[0].transpose(1, 2, 0).reshape(-1, 4)
    cell = ((xy[:, 1] // 16 + 32) * 65 + xy[:, 0] // 16 + 32).astype(int)
    with np.load(folder / 'FRESH_EXTERNAL_PREDICTIONS.npz') as z:
        expected = z['pred'][z['pass_id'] == pid]
    assert predicted.shape == (4225, 4) and np.isfinite(predicted).all()
    difference = float(np.max(abs(predicted[cell] - expected)))
    assert difference < .01, 'Investigate batch-size/precision or input mismatch.'
    result = dict(model=name, parameters=sum(p.numel() for p in net.parameters()),
                  hardware=torch.cuda.get_device_name(), input_shape=list(x.shape),
                  selected_tta=selected_tta, measurements=measurements,
                  prediction_max_difference_from_saved_batch2=difference,
                  scene=pid, model_sha256=data.sha(folder / 'FINAL_MODEL.pt'),
                  scope='Batch-one synchronized wall time, input already on GPU; includes model execution and augmentation/averaging, excludes disk I/O, preprocessing and host-device transfer. Eight warmups, 40 repetitions per setting, no concurrent training.')
    (OUT / (name + '.json')).write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result), flush=True)


def main():
    assert (HERE / 'final_neural_logs/ALL_COMPLETE.json').exists()
    OUT.mkdir(exist_ok=True)
    p = argparse.ArgumentParser(); p.add_argument('--model'); a = p.parse_args()
    if a.model:
        one(a.model); return
    selected = json.loads((HERE / 'MOTION_SECONDARY_LOCK.json').read_text())['selected_distributional']
    names = [selected, 'gprof_ce']
    for n in names:
        if not (OUT / (n + '.json')).exists():
            subprocess.run([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), '--model', n], check=True)
    records = {n: json.loads((OUT / (n + '.json')).read_text()) for n in names}
    q, g = [records[n] for n in names]
    ratios = {setting: g['measurements'][setting]['median_ms'] / q['measurements'][setting]['median_ms'] for setting in ['one_view', 'eight_view']}
    result = dict(status='COMPLETE_FROZEN_MODEL_INFERENCE_BENCHMARK', records=records,
                  gprof_to_selected_latency_ratio=ratios,
                  interpretation='Descriptive computational efficiency; does not establish an accuracy or novelty claim. Compare identical one-view or eight-view settings separately from development-selected deployment settings.')
    (OUT / 'RESULT.json').write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
