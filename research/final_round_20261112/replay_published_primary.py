"""Reproduce the published primary comparison from an extracted final ZIP.

Run with Python 3.12 and NumPy after the original adjudication. This command
checks the archived predictions, references and analysis code, then prints the
recomputed comparison. It never writes an analysis result or changes a choice.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE/'execution'
sys.path.insert(0, str(HERE/'design'))
from analyze_confirmation import comparison, evaluate, extract_entry, read, sha


def main():
    stats = read(HERE/'design/FINAL_STATISTICS.json')
    assert stats['status'] == 'COMPLETE_FIXED_CONFIRMATION_STATISTICS'
    analysis = HERE/'design/ANALYSIS_IMPLEMENTATION_LOCK.json'
    assert stats['analysis_implementation_lock_sha256'] == sha(analysis)
    for name, digest in read(analysis)['code_hashes'].items():
        assert sha(HERE/'design'/name) == digest
    selection = EX/'MODEL_SELECTION_LOCK.json'
    reference = EX/'confirmation_reference/REFERENCE.npz'
    predictions = EX/'CONFIRMATION_PREDICTIONS_LOCK.json'
    assert [sha(x) for x in [selection,reference,predictions]] == [stats[k] for k in ['selection_sha256','reference_sha256','predictions_lock_sha256']]
    with np.load(reference, allow_pickle=False) as archive:
        d = {k:archive[k] for k in ['Yclasses','storm','pass_id','tie','xy','query_classes','native_id']}
    lock = read(selection)
    entries = read(predictions)['predictions']
    evaluations = {}
    for role in ['candidate','baseline']:
        policy = lock[role]
        by_seed = {entry['seed']:entry for entry in entries if all(entry[k] == policy[k] for k in ['config','epoch','tta'])}
        assert set(by_seed) == set(lock['seeds'])
        probabilities = []
        for seed in lock['seeds']:
            entry = dict(by_seed[seed])
            file = f"{policy['config']}_seed{seed}_epoch{policy['epoch']}_{policy['tta']}.npz"
            entry['file'] = str(EX/'confirmation_predictions'/file)
            probabilities.append(extract_entry(entry,d)['full'])
        evaluations[role] = evaluate(d,np.mean(probabilities,axis=0))
    result = comparison(evaluations['candidate'],evaluations['baseline'])
    expected = stats['primary_comparison']
    for k in ['candidate_G','baseline_G','CI95','relative_G_reduction','candidate_MSE','baseline_MSE','MSE_ratio','storm_differences']:
        np.testing.assert_allclose(result[k],expected[k],rtol=0,atol=1e-12)
    assert result['practical_gate'] == expected['practical_gate']
    assert result['signflip']['p_value'] == expected['signflip']['p_value']
    print(json.dumps(dict(reproduced=True,comparison=result,final_model_choice=stats['final_model_choice']),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
