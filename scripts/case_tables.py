"""Descriptive tables for a completed case directory (same metrics as analyze_definitive_generation.py).
Reads records only; never generates or edits a plan. Usage: python scripts/case_tables.py <case_output_dir>"""
from pathlib import Path
import csv, json, sys
from itertools import combinations
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ijpr.common import read_json, DIMENSIONS
from ijpr.content_features import features, proposed_maturity

OUT = Path(sys.argv[1])
def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def overlap(a, b):
    a, b = set(a), set(b); return len(a & b) / len(a | b) if a | b else None

c = read_json(OUT / 'protocol.json')['configuration']
records = [read_json(p) for p in sorted((OUT / 'runs').glob('*.json'))]
entries, choices, targets = [], [], []
for r in records:
    for phase, key in [('initial', 'original_response'), ('final', 'final_response')]:
        if r.get(key):
            entries.append({'run_id': r['run_id'], 'condition': r['condition'], 'typology': r['typology'], 'phase': phase,
                            **features(r[key]), 'maturity': proposed_maturity(r[key])})
    rev = r.get('technical_revision', {})
    if rev.get('complete'):
        native = [json.loads(call['text']) for call in r['calls'][1:]]
        free = []
        for name, v in list(native[0]['packages'].items()) + [('digital', native[0]['digital'])]:
            choices.append({'run_id': r['run_id'], 'typology': r['typology'], 'package': name, 'choice_id': v['choice_id'], 'native_reason': v['case_reason']})
            free.append(v['case_reason'])
        for d, v in native[1]['maturity'].items():
            free.append(v['case_reason'])
            targets.append({'run_id': r['run_id'], 'typology': r['typology'], 'dimension': d, 'stipulated_current': c['scenario']['current_i5s'][d],
                            'proposed_target': v['target'], 'native_reason': v['case_reason'], 'achieved_maturity_verified': False})
        entries.append({'run_id': r['run_id'], 'condition': 'D', 'typology': r['typology'], 'phase': 'native_reasons',
                        **features(' '.join(free)), 'maturity': {d: v['target'] for d, v in native[1]['maturity'].items()}})
pairs = []
for cond in 'ABCD':
    for t in ['FD', 'PT', 'TT']:
        for phase in ['initial', 'final', 'native_reasons']:
            g = [e for e in entries if e['condition'] == cond and e['typology'] == t and e['phase'] == phase]
            for a, b in combinations(g, 2):
                comp = [d for d in DIMENSIONS if a['maturity'][d] is not None and b['maturity'][d] is not None]
                pairs.append({'condition': cond, 'typology': t, 'phase': phase, 'run_a': a['run_id'], 'run_b': b['run_id'],
                              **{k + '_jaccard': overlap(a[k], b[k]) for k in ['topics', 'recommendations', 'deliverables']},
                              'maturity_dimensions_comparable': len(comp),
                              'maturity_agreement': sum(a['maturity'][d] == b['maturity'][d] for d in comp) / len(comp) if comp else None})
write_csv(OUT / 'content_stability_pairs.csv', pairs)
write_csv(OUT / 'D_native_choices.csv', choices)
write_csv(OUT / 'D_proposed_targets.csv', targets)
print(len(pairs), 'pairs;', len(choices), 'choices;', len(targets), 'targets')
