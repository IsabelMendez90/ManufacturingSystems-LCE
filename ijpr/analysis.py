"""Plan-level exploratory analysis, independent ratings retained for agreement."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .common import read_json, DIMENSIONS
from .rubric import PROCEDURAL, QUALITY, SCREENING
from .verification import maturity
from .legacy_core import parse_section


def weighted_kappa(a, b, categories):
    """Linear weighted Cohen kappa on prespecified ordinal categories."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good], b[good]
    n = len(a)
    if not n:
        return np.nan, 0
    index = {v: i for i, v in enumerate(categories)}
    if any(v not in index for v in list(a) + list(b)):
        raise ValueError('Rating outside declared ordinal categories')
    table = np.zeros((len(categories), len(categories)), dtype=float)
    for x, y in zip(a, b):
        table[index[x], index[y]] += 1
    observed = table / n
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    weights = np.abs(np.subtract.outer(np.arange(len(categories)), np.arange(len(categories)))) / (len(categories) - 1)
    denominator = (weights * expected).sum()
    return (1 - (weights * observed).sum() / denominator if denominator > 0 else np.nan), n


def load_ratings(csv_path, correspondence, mode='definitive'):
    df = pd.read_csv(csv_path, keep_default_na=False,
                     dtype={'code': str, 'plan_id': str, 'dataset': str, 'rubric_hash': str})
    required = {'code', 'plan_id', 'dataset', 'mode', 'rubric_hash', 'dimension', 'criterion', 'score'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    df = df[df['mode'] == mode].copy()
    if df.empty:
        raise ValueError('No submitted ratings in the requested mode')
    if df[['dataset', 'rubric_hash']].nunique().max() != 1:
        raise ValueError('Analyze one blinded package and frozen rubric at a time')
    if df.duplicated(['code', 'plan_id', 'dimension', 'criterion']).any():
        raise ValueError('Duplicate independent assessment')
    key = pd.DataFrame(read_json(correspondence))
    if key['plan_id'].duplicated().any():
        raise ValueError('Duplicated anonymous correspondence')
    merged = df.merge(key, on='plan_id', how='left', validate='many_to_one')
    if merged['condition'].isna().any():
        raise ValueError('Unmapped anonymous plans')
    expected = {'procedural': set(PROCEDURAL), 'quality': set(QUALITY), 'screening': set(SCREENING)}
    for (code, plan), group in merged.groupby(['code', 'plan_id']):
        for dimension, criteria in expected.items():
            if set(group.loc[group.dimension == dimension, 'criterion']) != criteria:
                raise ValueError(f'Incomplete criterion set for {code}/{plan}/{dimension}')
    for dimension, allowed in [('procedural', [0, 0.5, 1]), ('quality', [1, 2, 3, 4, 5])]:
        mask = merged.dimension == dimension
        numeric = pd.to_numeric(merged.loc[mask, 'score'], errors='coerce')
        invalid = (~numeric.isin(allowed)) & (merged.loc[mask, 'score'] != 'Not assessable')
        if invalid.any() or (dimension == 'procedural' and numeric.isna().any()):
            raise ValueError('Invalid scale values')
    if not merged.loc[merged.dimension == 'screening', 'score'].isin(['Yes', 'No', 'Undetermined']).all():
        raise ValueError('Invalid technical-screening values')
    counts = merged.groupby('plan_id')['code'].nunique()
    if (counts < 2).any():
        raise ValueError('At least two independent raters per plan are required before analysis')
    return merged


def agreement(df):
    """Before consensus, per criterion, per rater pair; missing/NA pairs excluded explicitly."""
    rows = []
    numeric = df[df.dimension.isin(['procedural', 'quality'])].copy()
    numeric['numeric'] = pd.to_numeric(numeric['score'], errors='coerce')
    for (dimension, criterion), g in numeric.groupby(['dimension', 'criterion']):
        wide = g.pivot(index='plan_id', columns='code', values='numeric')
        categories = [0, .5, 1] if dimension == 'procedural' else [1, 2, 3, 4, 5]
        for a, b in combinations(wide.columns, 2):
            kappa, n = weighted_kappa(wide[a], wide[b], categories)
            pair = wide[[a, b]].dropna()
            rows.append(dict(dimension=dimension, criterion=criterion, rater_a=a, rater_b=b,
                             weighted_cohen_kappa=kappa, paired_plans=n,
                             exact_agreement=float((pair[a] == pair[b]).mean()) if n else np.nan,
                             undefined_reason='Zero expected disagreement' if n and np.isnan(kappa) else ''))
    return pd.DataFrame(rows)


def plan_scores(df):
    numeric = df[df.dimension.isin(['procedural', 'quality'])].copy()
    numeric['score'] = pd.to_numeric(numeric['score'], errors='coerce')
    keys = ['plan_id', 'condition', 'typology', 'repetition', 'dimension', 'criterion']
    result = numeric.groupby(keys, as_index=False).agg(score=('score', 'mean'),
                                                       assessable_raters=('score', 'count'))
    # One row per experimental plan and criterion, never one independent row per rater.
    result.loc[result.assessable_raters < 2, 'score'] = np.nan
    return result


def descriptives(plans):
    result = plans.groupby(['condition', 'typology', 'dimension', 'criterion']).agg(
        n_plans=('score', 'count'), mean=('score', 'mean'), sd=('score', 'std'),
        median=('score', 'median'), q1=('score', lambda x: x.quantile(.25)),
        q3=('score', lambda x: x.quantile(.75)), missing=('score', lambda x: x.isna().sum())
    ).reset_index().assign(iqr=lambda d: d.q3 - d.q1)
    rows = []
    for keys, group in plans.groupby(['condition', 'typology', 'dimension', 'criterion']):
        values = group.score.dropna()
        ceiling = 1 if keys[2] == 'procedural' else 5
        rows.append(dict(zip(['condition', 'typology', 'dimension', 'criterion'], keys),
                         ceiling_fraction=float((values == ceiling).mean()) if len(values) else np.nan))
    return result.merge(pd.DataFrame(rows), on=['condition', 'typology', 'dimension', 'criterion'])


def compare(x, y, rng, n_resamples=5000, paired=False):
    """Two-sided permutation and percentile bootstrap. Pair only explicitly shared seeds."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not len(x) or not len(y):
        return {}
    delta = x.mean() - y.mean()
    if paired:
        if len(x) != len(y):
            raise ValueError('Paired comparison requires complete matched blocks')
        d = x - y
        bootstrap = rng.choice(d, (n_resamples, len(d)), replace=True).mean(axis=1)
        null = (rng.choice([-1, 1], (n_resamples, len(d))) * d).mean(axis=1)
    else:
        bootstrap = (rng.choice(x, (n_resamples, len(x)), replace=True).mean(axis=1)
                     - rng.choice(y, (n_resamples, len(y)), replace=True).mean(axis=1))
        pooled = np.r_[x, y]
        null = np.empty(n_resamples)
        for i in range(n_resamples):
            shuffled = rng.permutation(pooled)
            null[i] = shuffled[:len(x)].mean() - shuffled[len(x):].mean()
    superiority = ((x[:, None] > y).mean() + .5 * (x[:, None] == y).mean())
    return dict(mean_difference=delta, ci_low=np.quantile(bootstrap, .025),
                ci_high=np.quantile(bootstrap, .975),
                probability_superiority=superiority, cliffs_delta=2 * superiority - 1,
                p_permutation=(1 + (np.abs(null) >= abs(delta) - 1e-12).sum()) / (n_resamples + 1),
                n_a=len(x), n_b=len(y))


def comparisons(plans, paired=False, n_resamples=5000):
    rng = np.random.default_rng(20261129)
    rows = []
    for (typology, dimension, criterion), g in plans.groupby(['typology', 'dimension', 'criterion']):
        for a, b in combinations('ABCD', 2):
            x = g[g.condition == a].set_index('repetition')['score'].dropna()
            y = g[g.condition == b].set_index('repetition')['score'].dropna()
            if paired:
                common = x.index.intersection(y.index)
                x, y = x.loc[common], y.loc[common]
            result = compare(x.to_numpy(), y.to_numpy(), rng, n_resamples, paired)
            if result:
                rows.append(dict(typology=typology, dimension=dimension, criterion=criterion,
                                 a=a, b=b, paired=paired, **result))
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    # Holm adjustment across the complete reported family; no selective significance testing.
    p = result.p_permutation.to_numpy()
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    result['p_holm'] = np.empty(len(p)); result.loc[order, 'p_holm'] = adjusted
    return result


def screening(df):
    error = df[df.dimension == 'screening'].copy()
    error['yes'] = error.score == 'Yes'
    error['undetermined'] = error.score == 'Undetermined'
    plans = error.groupby(['plan_id', 'condition', 'typology', 'criterion'], as_index=False).agg(
        raters=('code', 'nunique'), yes_count=('yes', 'sum'), undetermined_count=('undetermined', 'sum'))
    plans['any_rater_flag'] = plans.yes_count > 0
    plans['all_raters_flag'] = plans.yes_count == plans.raters
    return plans


def operational_records(benchmark):
    rows, guardrails, stability = [], [], []
    # Lexical overlap is a descriptive proxy only; it does not establish engineering equivalence.
    from .knowledge import get_kb_entries
    lexicons = {'tools': set(), 'deliverables': set()}
    for entry in get_kb_entries():
        lexicons['tools'].update(entry['representative_tools_methods'])
        lexicons['deliverables'].update(entry['expected_deliverables_tollgates'])
    for path in sorted((Path(benchmark) / 'runs').glob('*.json')):
        r = read_json(path)
        base = {k: r[k] for k in ['run_id', 'condition', 'typology', 'repetition', 'status']}
        rows.append({**base, **{k: r.get(k) for k in ['input_tokens', 'output_tokens', 'cost',
                                                   'latency_seconds', 'refinements', 'token_usage_complete']}})
        drafts = r.get('drafts', [])
        for label, checks in [('pre', drafts[0]['checks'] if drafts else {}),
                              ('post_refinement', drafts[-1]['checks'] if drafts else {}),
                              ('post_controller', r.get('final_checks', {}))]:
            for rule, value in checks.items():
                guardrails.append({**base, 'phase': label, 'rule': rule, 'passed': value['passed']})
        text = r.get('final_response', '')
        levels = maturity(parse_section(text, 'Expected I5S Maturity') or text)
        stability.append({**base, **{f'maturity_{d}': v for d, v in levels.items()},
                          **{name: sorted(term for term in terms if term.casefold() in text.casefold())
                             for name, terms in lexicons.items()}})
    features = pd.DataFrame(stability)
    overlap = []
    if not features.empty:
        for (condition, typology), g in features[features.status.isin(['complete', 'verification_failed'])].groupby(['condition', 'typology']):
            for a, b in combinations(g.to_dict('records'), 2):
                row = dict(condition=condition, typology=typology, run_a=a['run_id'], run_b=b['run_id'])
                for field in ['tools', 'deliverables']:
                    x, y = set(a[field]), set(b[field])
                    row[field + '_jaccard'] = len(x & y) / len(x | y) if x | y else np.nan
                for dim in DIMENSIONS:
                    x, y = a['maturity_' + dim], b['maturity_' + dim]
                    row['maturity_' + dim + '_equal'] = x == y if pd.notna(x) and pd.notna(y) else np.nan
                overlap.append(row)
    return pd.DataFrame(rows), pd.DataFrame(guardrails), features, pd.DataFrame(overlap)


def analyze(ratings, key, benchmark, out, mode='definitive', n_resamples=5000):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df = load_ratings(ratings, key, mode)
    agreement(df).to_csv(out / 'agreement_before_adjudication.csv', index=False)
    plans = plan_scores(df)
    plans.to_csv(out / 'plan_criterion_scores.csv', index=False)
    descriptives(plans).to_csv(out / 'descriptive_statistics.csv', index=False)
    config = read_json(Path(benchmark) / 'protocol.json')['configuration']
    comparisons(plans, paired=config['seed_policy'] == 'per_repetition', n_resamples=n_resamples).to_csv(
        out / 'exploratory_comparisons.csv', index=False)
    screening(df).to_csv(out / 'technical_screening_by_plan.csv', index=False)
    for name, data in zip(['run_costs_and_failures', 'guardrail_phases', 'stability_features', 'within_cell_overlap'],
                          operational_records(benchmark)):
        data.to_csv(out / (name + '.csv'), index=False)
    return {'experimental_plans': int(df.plan_id.nunique()), 'independent_raters': int(df.code.nunique()),
            'rating_rows': len(df), 'mode': mode,
            'note': 'Criterion-level exploratory comparisons; average raters within plan. No adjudicated scores used.'}
