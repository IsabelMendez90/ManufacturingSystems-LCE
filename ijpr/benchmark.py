"""Resumable experiment. Pending network calls require reconciliation before resumption."""
from contextlib import contextmanager
from pathlib import Path
import random
import sys
import importlib.metadata
from .common import ROOT, TYPOLOGIES, DIMENSIONS, digest, now, read_json, write_json
from .knowledge import load_kb
from .prompts import build, stage_prompt, refinement_prompt
from .backends import make_client, payload
from .verification import verify, passed, violations, VERIFIER_VERSION
from .content_features import features
from .controller_policy import apply_policy
from .patch_refinement import patch_spec, schema_for, prompt as patch_prompt, parse_patch, apply_patch as apply_additions
from .processing import reconstruct, kb_stage_views, rationales, validate_views, parse_views


def validate_config(c):
    if c['repetitions'] not in (5, 10):
        raise ValueError('Protocol supports 5 or 10 independent generations per cell')
    if c['temperature'] != 0.2 or c['max_refinements'] < 0 or c['max_tokens'] < 1:
        raise ValueError('Invalid generation settings')
    if c['seed_policy'] not in ('omit', 'per_repetition'):
        raise ValueError('Unknown seed policy')
    if c.get('backend', 'openrouter') == 'ollama':
        if c['provider'] != 'ollama-local' or len(c['model_digest']) != 64:
            raise ValueError('The local model digest and provider must be pinned')
        if c['num_ctx'] <= c['max_tokens']:
            raise ValueError('Local context must accommodate input and output')
    if c.get('refinement_mode') == 'additive_json_patch' and c.get('backend') != 'ollama':
        raise ValueError('The JSON patch backend is currently implemented for local Ollama only')
    if c.get('structured_technical_revision') and (
            c.get('backend') != 'ollama' or c['max_refinements'] != 2 or c.get('fd_technical_revision')):
        raise ValueError('Common structured controller requires Ollama, two revisions and no FD-only override')
    if set(c['scenario']['current_i5s']) != set(DIMENSIONS):
        raise ValueError('Expected five I5S dimensions')
    if any(type(x) is not int or not 0 <= x <= 4 for x in c['scenario']['current_i5s'].values()):
        raise ValueError('Maturity must be integer 0-4')
    if c['scenario']['documents']:
        raise ValueError('Appendix B protocol has no uploaded documents; amend protocol explicitly')
    for condition in 'ABCD':
        for typology in TYPOLOGIES:
            build(c, condition, typology)


def protocol(c):
    _, kb = load_kb()
    code = {p.name: digest(p.read_bytes()) for p in sorted((ROOT / 'ijpr').glob('*.py'))}
    dependencies = {name: importlib.metadata.version(name)
                    for name in ['requests', 'numpy', 'pandas', 'streamlit']}
    return {'configuration': c, 'kb': kb, 'code_hashes': code,
            'dependencies': dependencies, 'python': sys.version,
            'protocol_id': digest({'config': c, 'kb': kb, 'code': code,
                                   'dependencies': dependencies, 'python': sys.version})}


def schedule(c):
    jobs = [{'condition': k, 'typology': t, 'repetition': i,
             'run_id': f'{k}_{t}_{i:02d}'}
            for k in 'ABCD' for t in TYPOLOGIES for i in range(1, c['repetitions'] + 1)]
    random.Random(c['schedule_seed']).shuffle(jobs)
    return jobs


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Left behind on a hard crash by design. Inspect before manually removing.
    with path.open('x', encoding='utf-8') as f:
        f.write(now())
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def prepare(c, out):
    validate_config(c)
    out = Path(out)
    p = protocol(c)
    file = out / 'protocol.json'
    if file.exists() and read_json(file)['protocol_id'] != p['protocol_id']:
        raise ValueError('Protocol/code/KB changed. Use a new output directory.')
    for name, expected in p['code_hashes'].items():
        data = (ROOT / 'ijpr' / name).read_bytes()
        if digest(data) != expected:
            raise ValueError('Source changed while preparing protocol snapshot')
        target = out / 'code_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and digest(target.read_bytes()) != expected:
            raise ValueError('Refusing to replace an inconsistent source snapshot')
        if not target.exists():
            target.write_bytes(data)
    write_json(file, p)
    write_json(out / 'schedule.json', schedule(c))
    prompts = {f'{k}_{t}': build(c, k, t) for k in 'ABCD' for t in TYPOLOGIES}
    write_json(out / 'prompt_review.json', prompts)
    return p


def execute_run(c, job, out, client, protocol_id, *, initial_plan=None):
    out = Path(out)
    file = out / 'runs' / (job['run_id'] + '.json')
    r = read_json(file) if file.exists() else {
        **job, 'protocol_id': protocol_id, 'started_at': now(), 'status': 'running', 'calls': []}
    if r['protocol_id'] != protocol_id:
        raise ValueError('Run belongs to a different protocol')
    if initial_plan is not None:
        if digest(initial_plan['text']) != initial_plan['text_digest']:
            raise ValueError('Imported plan text digest mismatch')
        if r.get('imported_initial_plan', initial_plan)['text_digest'] != initial_plan['text_digest']:
            raise ValueError('Imported baseline changed within the same repair run')
        r['imported_initial_plan'] = initial_plan
        r['initial_response_origin'] = 'saved_plan_import; not a new model generation'
    else:
        r.setdefault('initial_response_origin', 'new_model_generation')
    if r['status'] in ('complete', 'verification_failed', 'technical_screen_failed', 'invalid_output', 'incomplete', 'error', 'route_mismatch'):
        return r

    def call(label, messages, response_schema=None):
        existing = next((x for x in r['calls'] if x['label'] == label), None)
        if existing:
            if existing['status'] != 'received':
                raise RuntimeError('Unresolved call. Reconcile with provider logs; automatic retry disabled.')
            return existing
        entry = {'label': label, 'started_at': now(), 'status': 'pending',
                 'request': payload(c, messages, job['repetition'])}
        if response_schema is not None:
            entry['request']['format'] = response_schema
        r['calls'].append(entry)
        write_json(file, r)  # Persist intent before making a possibly paid call.
        try:
            data, elapsed = client.generate(entry['request'])
        except Exception as exc:
            entry['status'] = 'uncertain'
            entry['error_type'] = type(exc).__name__
            # Preserve pending/uncertain outcome; no silent regeneration on resume.
            write_json(file, r)
            raise
        entry.update(status='received', raw_response=data, latency_seconds=elapsed, ended_at=now())
        choice = data['choices'][0]
        entry['text'] = choice.get('message', {}).get('content') or ''
        entry['finish_reason'] = choice.get('finish_reason')
        entry['usage'] = data.get('usage', {})
        entry['cost'] = data.get('usage', {}).get('cost')
        entry['returned_model'] = data.get('model')
        entry['returned_provider'] = data.get('provider')
        write_json(file, r)
        # Alias resolution must be explicitly documented, never silently accepted.
        if data.get('model') != c['model']:
            r['status'] = 'route_mismatch'
            write_json(file, r)
            raise RuntimeError('Returned model differs from the frozen model identifier')
        expected_providers = getattr(client, 'expected_provider_names', None)
        if expected_providers and data.get('provider') not in expected_providers:
            r['status'] = 'route_mismatch'
            write_json(file, r)
            raise RuntimeError('Returned provider missing or different from the pinned endpoint')
        return entry

    feedback = None
    drafts = []
    selected = None
    count = 1 + (c['max_refinements'] if job['condition'] == 'D' else 0)
    try:
        if c.get('structured_technical_revision') and job['condition'] == 'D':
            if initial_plan is not None:
                raise ValueError('Definitive structured controller requires fresh initial generations')
            from .technical_controller import execute
            return execute(c, job, out, r, call, file)
        if c.get('fd_technical_revision') and job['condition'] == 'D' and job['typology'] == 'FD':
            if initial_plan is not None or c['max_refinements'] != 2:
                raise ValueError('FD technical pilot requires a fresh baseline and two bounded revision calls')
            from .fd_quality import execute
            return execute(c, job, out, r, call, file)
        for i in range(count):
            spec = (patch_spec(selected['checks']) if i and c.get('refinement_mode') == 'additive_json_patch' else None)
            messages = (build(c, job['condition'], job['typology']) if i == 0 else
                        patch_prompt(c, job['typology'], selected['checked_text'], selected['checks'], spec) if spec else
                        refinement_prompt(c, job['typology'], selected['checked_text'], feedback))
            imported = i == 0 and initial_plan is not None
            entry = ({'label': 'draft_0', 'text': initial_plan['text'], 'finish_reason': 'stop'} if imported else
                     call(f'draft_{i}', messages, schema_for(spec, job['typology']) if spec else None))
            plan_text = entry['text']
            patch_data, patch_operation, patch_error = None, None, None
            if spec:
                try:
                    if entry['finish_reason'] != 'stop':
                        raise ValueError('Truncated JSON patch cannot be applied')
                    patch_data = parse_patch(entry['text'], spec, job['typology'])
                    plan_text, patch_operation = apply_additions(selected['checked_text'], patch_data)
                except (ValueError, TypeError) as exc:
                    plan_text = selected['checked_text']
                    patch_error = str(exc)
            raw_checks = verify(plan_text, job['typology'], c['scenario'])
            checked_text, policy_repairs = (apply_policy(plan_text, job['typology'], c['scenario'])
                if job['condition'] == 'D' and c.get('enforce_input_governance', False)
                else (plan_text, []))
            checks = verify(checked_text, job['typology'], c['scenario'])
            candidate = {'call': entry['label'], 'text': plan_text, 'checks': checks,
                         'checked_text': checked_text, 'raw_checks': raw_checks,
                         'policy_repairs': policy_repairs, 'content_features': features(checked_text),
                         'response_kind': 'json_addition_patch' if spec else 'full_plan',
                         'native_generation_text': None if imported else entry['text'],
                         'generation_performed': not imported, 'patch': patch_data,
                         'patch_operation': patch_operation, 'patch_error': patch_error,
                         'patch_base_call': selected['call'] if spec else None}
            introduced = violations(checks) - violations(selected['checks']) if selected else set()
            lost_topics = set(selected['content_features']['topics']) - set(candidate['content_features']['topics']) if selected else set()
            accepted = entry['finish_reason'] == 'stop' and bool(entry['text'].strip()) and not introduced and not lost_topics and not patch_error
            candidate.update(accepted=accepted, introduced_violations=sorted(introduced),
                             lost_content_topics=sorted(lost_topics))
            drafts.append(candidate)
            if selected is None or accepted:
                selected = candidate
            r['drafts'] = drafts
            r['original_response'] = drafts[0]['text']
            r['post_refinement_response'] = selected['text']
            r['selected_draft_call'] = selected['call']
            r['verifier_version'] = VERIFIER_VERSION
            write_json(file, r)
            if entry['finish_reason'] != 'stop' or not entry['text'].strip():
                r.setdefault('incomplete_attempts', []).append(entry['label'])
                if selected is candidate:
                    r['status'] = 'incomplete'
                break
            if job['condition'] != 'D' or passed(selected['checks']):
                break
            feedback = {k: x['findings'] for k, x in selected['checks'].items() if not x['passed']}
            if introduced or lost_topics:
                feedback['preserve_satisfied_constraints'] = sorted(introduced | {'content:' + x for x in lost_topics})
        original = drafts[0]['text']
        refined = selected['text']
        final = selected['checked_text']
        transformations = []
        for d in drafts:
            if d['accepted']:
                transformations.extend({**operation, 'draft_call': d['call']} for operation in d['policy_repairs'])
                if d.get('patch_operation'):
                    transformations.append({**d['patch_operation'], 'draft_call': d['call']})
        if job['condition'] == 'D' and r['status'] != 'incomplete':
            if c['legacy_reconstruction']:
                proposal, legacy_changes = reconstruct(final, TYPOLOGIES[job['typology']], c['scenario']['stages'])
                proposal_checks = verify(proposal, job['typology'], c['scenario'])
                new_violations = violations(proposal_checks) - violations(selected['checks'])
                removed_topics = set(features(final)['topics']) - set(features(proposal)['topics'])
                apply = not new_violations and not removed_topics
                for change in legacy_changes:
                    change.update(applied=apply, introduced_violations=sorted(new_violations), lost_content_topics=sorted(removed_topics))
                transformations.extend(legacy_changes)
                if apply:
                    final = proposal
            r.update(final_response=final, transformations=transformations)
            write_json(file, r)
            stage = call('stage_views', stage_prompt(c, final))
            try:
                views = parse_views(stage['text'])
            except (ValueError, TypeError):
                views = None
            valid = stage['finish_reason'] == 'stop' and validate_views(views, c['scenario']['stages'])
            r['stage_views'] = views if valid else kb_stage_views(
                TYPOLOGIES[job['typology']], c['scenario']['stages'])
            r['stage_views_origin'] = 'LLM extraction' if valid else 'deterministic KB fallback, additional content'
            r['maturity_rationales'] = rationales(final, c['scenario']['current_i5s'])
        final_checks = verify(final, job['typology'], c['scenario'])
        r.update(original_response=original, post_refinement_response=refined,
                 final_response=final, transformations=transformations, drafts=drafts,
                 final_checks=final_checks, refinements=len(drafts) - 1,
                 accepted_refinements=sum(d['accepted'] for d in drafts[1:]),
                 last_generated_response=drafts[-1]['native_generation_text'], selected_draft_call=selected['call'],
                 controller_adjusted_response=selected['checked_text'],
                 verification_passed=passed(final_checks), ended_at=now())
        if r['status'] != 'incomplete':
            r['status'] = 'complete' if job['condition'] != 'D' or passed(final_checks) else 'verification_failed'
        r['input_tokens'] = sum(x['usage'].get('prompt_tokens', 0) for x in r['calls'])
        r['output_tokens'] = sum(x['usage'].get('completion_tokens', 0) for x in r['calls'])
        r['token_usage_complete'] = all('prompt_tokens' in x['usage'] and 'completion_tokens' in x['usage'] for x in r['calls'])
        costs = [x['cost'] for x in r['calls']]
        r['cost'] = sum(costs) if costs and all(x is not None for x in costs) else None
        r['latency_seconds'] = sum(x['latency_seconds'] for x in r['calls'])
        r['kb'] = load_kb()[1] if job['condition'] in 'CD' else None
        write_json(file, r)
        return r
    except Exception as exc:
        r['error'] = {'type': type(exc).__name__, 'message': str(exc), 'at': now()}
        # Do not mark uncertain provider calls retryable or erase persisted evidence.
        if r['status'] != 'route_mismatch':
            r['status'] = 'error'
        write_json(file, r)
        raise


def run(c, out, live=False, max_plans=1):
    if live and c.get('fd_technical_revision'):
        raise ValueError('FD technical protocol is pilot-only; definitive generation is disabled')
    out = Path(out)
    p = prepare(c, out)
    if not live:
        return {'mode': 'prompt-only dry run', 'planned_plans': len(schedule(c)), 'api_calls': 0}
    freeze = read_json(out / 'validation.json')
    if freeze.get('protocol_id') != p['protocol_id'] or not all(freeze.get(k) is True for k in
            ('prompts_reviewed', 'conditions_equivalent', 'controller_reviewed', 'rubric_calibrated')):
        raise ValueError('Validation required before definitive generations')
    client = make_client(c)
    preflight = client.preflight(c)
    endpoint = client.validate_route(c, preflight)
    client.expected_provider_names = {endpoint.get('provider_name')} - {None}
    if not client.expected_provider_names:
        raise ValueError('Endpoint does not identify its provider; route cannot be verified')
    write_json(out / ('preflight_' + now().replace(':', '-') + '.json'), preflight)
    if not endpoint:
        raise ValueError('No pinned route')
    done = []
    with lock(out / '.benchmark.lock'):
        for job in schedule(c):
            if len(done) >= max_plans:
                break
            file = out / 'runs' / (job['run_id'] + '.json')
            if file.exists() and read_json(file).get('status') in (
                    'complete', 'verification_failed', 'incomplete', 'error', 'route_mismatch'):
                continue
            load_kb()  # Revalidate the frozen source on every independent plan.
            done.append(execute_run(c, job, out, client, p['protocol_id']))
    return {'executed_plans': len(done), 'protocol_id': p['protocol_id']}
