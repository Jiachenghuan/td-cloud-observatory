"""One selection from the fully exposed previous20, only after all27 predictions."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json
import numpy as np
from evaluation_core import read, sha, canonical_probability, evaluate, validate_reference, calibration

HERE = Path(__file__).resolve().parent
SEEDS = [2026111201, 2026111211, 2026111221]
CONFIGS = ['B0', 'C', 'D', 'E', 'I']
POLICIES = [('B0', 160)] + [(m, e) for m in CONFIGS[1:] for e in [20, 40]]
CONTRACTS = ['IMPLEMENTATION_CONTRACT.json', 'VALIDATION_PROTOCOL.json', 'CORE_SUPPLEMENT_V2.json']

def contract_hashes():
    return {name: sha(HERE / name) for name in CONTRACTS}

def save_once(path, value):
    path = Path(path)
    if path.exists():
        raise ValueError('Refuse to overwrite frozen artifact: ' + str(path))
    temporary=path.with_suffix(path.suffix+'.writing')
    with temporary.open('x',encoding='utf8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.rename(path)

def policy(row):
    return dict(config=row['config'], epoch=int(row['epoch']), tta='tta')

def required_predictions(selection):
    needed = {(m, s, 160 if m == 'B0' else 40) for m in CONFIGS for s in SEEDS}
    for role in ['baseline', 'candidate']:
        p = selection[role]
        needed |= {(p['config'], s, p['epoch']) for s in SEEDS}
    return [dict(config=m, seed=s, epoch=e, tta='tta') for m,s,e in sorted(needed)]

def choose(rows):
    expected = set(POLICIES)
    if len(rows) != len(expected) or {(r['config'], r['epoch']) for r in rows} != expected:
        raise ValueError('Selection needs all nine three-seed policies')
    if not all(np.isfinite([r['G'], r['MSE']]).all() and min(r['G'],r['MSE']) >= 0 for r in rows):
        raise ValueError('Invalid development metrics')
    b0 = next(r for r in rows if r['config'] == 'B0')
    eligible = [r for r in rows if r['config'] in ['C','D','I'] and r['MSE'] <= 1.02*b0['MSE']]
    priority = {m:i for i,m in enumerate(['B0','C','D','I'])}
    baseline = min([b0]+eligible, key=lambda r:(r['G'],priority[r['config']],r['MSE'],r['epoch']))
    candidates = [r for r in rows if r['config'] == 'E']
    admissible = [r for r in candidates if r['MSE'] <= 1.02*baseline['MSE']]
    candidate = min(admissible or candidates, key=lambda r:(r['G'],r['MSE'],r['epoch']))
    return dict(baseline=policy(baseline), candidate=policy(candidate), baseline_score=baseline,
                candidate_score=candidate, original_B0_score=b0, development_guard_passed=bool(admissible),
                admissible_baselines=[policy(r) for r in [b0]+eligible])

def development_prediction(path, d, ready_sha):
    report = read(path.with_suffix('.json'))
    if report['status'] != 'COMPLETE' or report['prediction_sha256'] != sha(path) or report['bank_ready_sha256'] != ready_sha:
        raise ValueError('Prediction receipt mismatch: '+str(path))
    if report['new_confirmation_labels_read'] is not False:
        raise ValueError('Fresh labels accessed during development')
    with np.load(path, allow_pickle=False) as z:
        for key in ['storm','pass_id','tie','xy']:
            np.testing.assert_array_equal(z[key], d[key])
        np.testing.assert_array_equal(z['class_order'], [0,1,2,4])
        full, rounding = canonical_probability(z['tta_full'], with_receipt=True)
        observed = canonical_probability(z['tta_observed'])
    if full.shape != d['Yclasses'].shape or observed.shape != full.shape:
        raise ValueError('Prediction shape mismatch')
    return full, observed, dict(file=str(path.resolve()), sidecar_sha256=sha(path.with_suffix('.json')),
                                **report, probability_rounding=rounding)

def run(execution, output):
    execution, output = Path(execution), Path(output)
    # An already frozen selection is returned only if its exact inputs still match.
    if output.exists():
        frozen = read(output)
        if frozen['contract_hashes'] != contract_hashes() or frozen['selection_code_sha256'] != sha(Path(__file__)) or frozen['evaluation_code_sha256'] != sha(HERE/'evaluation_core.py'):
            raise ValueError('Selection code/contract changed after lock')
        for key,name in [('development_ready_sha256','READY.json'),('reference_sha256','REFERENCE.npz'),('rows_sha256','ROWS.npz')]:
            if sha(execution/'development_bank'/name)!=frozen[key]:raise ValueError('Frozen development input changed')
        for entry in frozen['prediction_manifest']:
            if sha(entry['file']) != entry['prediction_sha256'] or sha(Path(entry['file']).with_suffix('.json')) != entry['sidecar_sha256']:
                raise ValueError('Locked development predictions changed')
        return frozen
    bank = execution / 'development_bank'
    ready = read(bank/'READY.json')
    if ready['status'] != 'COMPLETE_PREVIOUS20_EXPOSED_DEVELOPMENT_BANK' or ready['storms'] != 20:
        raise ValueError('Wrong development cohort')
    for name in ['ROWS.npz','REFERENCE.npz']:
        if sha(bank/name) != ready['files'][name]['sha256']:
            raise ValueError('Development source hash mismatch')
    paths = {(m,s,e):execution/'development_predictions'/m/f'seed{s}'/f'PRED_epoch{e}.npz' for m,e in POLICIES for s in SEEDS}
    missing = [str(p) for p in paths.values() if not p.exists() or not p.with_suffix('.json').exists()]
    if missing:
        raise ValueError(f'No partial selection: {len(missing)}/27 predictions missing')
    with np.load(bank/'ROWS.npz', allow_pickle=False) as z:
        d = {k:z[k].copy() for k in ['Yclasses','storm','pass_id','tie','xy']}
    validate_reference(d)
    with np.load(bank/'REFERENCE.npz', allow_pickle=False) as z:
        lookup = {str(t):i for i,t in enumerate(z['tie'])}
        ix = np.array([lookup[str(t)] for t in d['tie']])
        for k in d:
            np.testing.assert_array_equal(d[k], z[k][ix])
    if len(set(d['storm'])) != 20 or len(set(d['pass_id'])) != 35:
        raise ValueError('Changed exposed development membership')
    summaries, manifest, details, seed_metrics = [], [], {}, []
    for m,e in POLICIES:
        full, observed = [], []
        for s in SEEDS:
            p,o,entry = development_prediction(paths[(m,s,e)], d, sha(bank/'READY.json'))
            if (entry['config'],entry['seed'],entry['epoch']) != (m,s,e):
                raise ValueError('Receipt model identity mismatch')
            checkpoint = execution/'checkpoints'/f'B0_seed{s}_epoch160.pt' if m == 'B0' else execution/'models'/m/f'seed{s}'/f'MODEL_epoch{e}.pt'
            if sha(checkpoint) != entry['checkpoint_sha256']:
                raise ValueError('Checkpoint binding mismatch')
            full.append(p); observed.append(o); manifest.append(entry)
            seed_metrics.append(dict(config=m,epoch=e,seed=s,full=evaluate(d,p,perpass=True),observed=evaluate(d,o)))
        p,o = np.mean(full,axis=0),np.mean(observed,axis=0)
        ev,oev = evaluate(d,p,perpass=True),evaluate(d,o)
        summaries.append(dict(config=m,epoch=e,tta='tta',G=ev['macro']['radial_G'],MSE=ev['macro']['cell_MSE'],observed_G=oev['macro']['radial_G']))
        details[f'{m}_{e}'] = dict(full=ev,observed=oev,calibration=calibration(d,p))
    selection = choose(summaries)
    result = dict(status='FROZEN_ONCE_EXPOSED20_DEVELOPMENT_SELECTION',UTC=datetime.now(timezone.utc).isoformat(),
                  **selection,seeds=SEEDS,contract_hashes=contract_hashes(),selection_code_sha256=sha(Path(__file__)),
                  evaluation_code_sha256=sha(HERE/'evaluation_core.py'),development_ready_sha256=sha(bank/'READY.json'),
                  reference_sha256=sha(bank/'REFERENCE.npz'),rows_sha256=sha(bank/'ROWS.npz'),prediction_manifest=manifest,
                  policy_scores=summaries,policy_evaluations=details,seed_evaluations=seed_metrics,
                  selection_authority='Float64 canonicalized saved probabilities, equal three-seed probability means; fullcell G. No best-seed selection.',
                  primary_candidate_fixed='E',development_storms=20,development_passes=35,
                  new_confirmation_labels_read=False,development_cohort_previously_exposed=True,
                  fullcell_scope='Same eligible16km cells as reference; fullcell output is not strictly the same within-cell query support.',
                  no_confirmation_reselection=True)
    result['required_confirmation_predictions'] = required_predictions(result)
    save_once(output,result)
    return result

if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--execution',type=Path,default=HERE.parent/'execution');ap.add_argument('--output',type=Path,default=HERE/'DEVELOPMENT_SELECTION.json');args=ap.parse_args()
    result=run(args.execution,args.output)
    print(json.dumps({k:result[k] for k in ['status','baseline','candidate','development_guard_passed']},indent=2))
