"""Common three-call controller. IDs replace repeated reference prose, not free reasoning."""
import json
from .common import TYPOLOGIES, DIMENSIONS, now, write_json
from .prompts import build, bounded, SYSTEM
from .fd_quality import obj, string, validate, render, technical_screens
from .decision_sources import sources_for, VERSION
from .knowledge import get_kb_entries
from .maturity_anchors import prompt_text
from .verification import verify, passed
from .content_features import features, proposed_maturity

VERSION_CONTROLLER = 'LCE-I5S-structured-controller-1.0'

def schemas(c):
    package = obj({'choice_id': {'enum': [0, 1]}, 'case_reason': string(), 'reviewer': string()})
    engineering = obj({'packages': obj({k: package for k in sources_for('FD')['decisions']}),
        'risks': obj({k: obj({'verification_owner': string()}) for k in sources_for('FD')['risks']}),
        'digital': package})
    lifecycle = obj({'stages': obj({s: obj({'decision_gate': string(), 'reviewer': string()})
                                   for s in c['scenario']['stages']}),
        'maturity': obj({d: obj({'target': {'enum': list(range(5))},
            'case_reason': string(), 'reviewer': string()}) for d in DIMENSIONS})})
    return engineering, lifecycle

def messages(c, typology, phase, baseline, engineering=None):
    source = sources_for(typology)
    scenario = dict(c['scenario']); scenario.pop('provenance', None)
    scenario['typology'] = TYPOLOGIES[typology]
    common = ('Construct a revised early-stage ' + TYPOLOGIES[typology] + ' plan through the requested JSON fields. '
        'All activities and evidence are proposed. Plant data and achieved capabilities are unknown. '
        'Never invent measurements, numerical targets, implemented benefits, mandatory certification or approval authority. '
        'Write concise COMPLETE explanations, usually one sentence of 12-25 words. There is no character ceiling. '
        'Do not pad words with extra spaces. AI is advisory; operational changes require human review and approval. '
        'Return compact JSON only. Low-quality explanations are recorded, not polished by the controller.\n')
    if phase == 1:
        # Fixed assessment projection avoids an expanding plan plus catalog exceeding the input budget.
        # No prior text is silently truncated, and the native baseline remains in the run record.
        prior = {'topics': features(baseline)['topics'], 'proposed_maturity': proposed_maturity(baseline),
                 'checks': {k: v['findings'] for k, v in verify(baseline, typology, c['scenario']).items()}}
        task = ('Select choice_id 0 or 1 for each engineering package and the digital alternative. '
            'The source pairs each method with its required acceptance evidence. Explain WHY that choice suits '
            'this scenario, with a selection condition or limitation. Do not merely repeat the task or promise optimization. '
            'For each preliminary risk, identify a proposed verification role and how mitigation evidence will be checked. '
            'Treat risks as hypotheses, not observed failures.\nCANDIDATE SOURCE\n'
            + json.dumps({k: source[k] for k in ['version','decisions','risks','digital']}, separators=(',', ':'))
            + '\nINITIAL DRAFT ASSESSMENT PROJECTION\n' + json.dumps(prior, separators=(',', ':')))
    else:
        entries = [{'stage': e['lce_stage'], 'activity': e['core_activity'],
                    'deliverables': e['expected_deliverables_tollgates']}
                   for e in get_kb_entries(TYPOLOGIES[typology])]
        task = ('For every selected LCE stage write the evidence and acceptance/review gate, not merely an approval label. '
            'State what the reviewer must inspect or test before transition. For every I5S dimension choose a conditional '
            'target independently, with a reason addressing that target capability and the chosen engineering work. '
            'Unknown evidence alone does not justify an increase. Retaining the stipulated level is allowed. '
            'Do not claim achieved maturity. Lower-level prerequisites remain required.\nCAPABILITY ANCHORS\n'
            + prompt_text() + '\nSTAGE SOURCE\n' + json.dumps(entries, separators=(',', ':'))
            + '\nSELECTED ENGINEERING DECISIONS\n' + json.dumps({
                'methods': {k: v['decision_method'] for k, v in engineering['packages'].items()},
                'digital': engineering['digital']['use_case']}, separators=(',', ':')))
    return bounded([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content':
        common + '\nSCENARIO\n' + json.dumps(scenario, separators=(',', ':')) + '\n' + task}], c['prompt_character_limit'])

def expand_engineering(typology, selections):
    source = sources_for(typology)
    packages = {}
    for name, selection in selections['packages'].items():
        method, evidence = source['decisions'][name]['choices'][selection['choice_id']]
        packages[name] = {'missing_inputs': source['decisions'][name]['inputs'],
            'decision_method': method, 'acceptance_evidence': evidence,
            'case_reason': selection['case_reason'], 'reviewer': selection['reviewer']}
    risks = {k: {'hazard_or_failure': v[0], 'consequence': v[1], 'mitigation': v[2],
        **selections['risks'][k]} for k, v in source['risks'].items()}
    d = selections['digital']
    return {'packages': packages, 'risks': risks, 'digital': {
        **source['digital'][d['choice_id']], 'case_reason': d['case_reason'], 'reviewer': d['reviewer']}}

def expand_lifecycle(typology, selections):
    evidence = sources_for(typology)['maturity_evidence']
    return {'stages': selections['stages'], 'maturity': {d: {
        **item, 'capability_gap': f'The scenario does not verify {d} level {item["target"]} capability. The target remains conditional.',
        'target_evidence': evidence[d][item['target']],
        'prerequisite_evidence': ' '.join(evidence[d][1:item['target']]) if item['target'] > 1 else
            'Verify the stipulated baseline and document evidence gaps before claiming achieved capability.'}
        for d, item in selections['maturity'].items()}}

def execute(c, job, out, r, call, file):
    typology = job['typology']
    initial = call('draft_0', build(c, 'D', typology))
    selected_text = initial['text']
    native, engineering, lifecycle = [], None, None
    failure = None
    if initial['finish_reason'] != 'stop':
        failure = {'kind': 'incomplete', 'call': 'draft_0', 'reason': 'Initial output did not end normally'}
    else:
        for i, schema in enumerate(schemas(c), 1):
            entry = call(f'draft_{i}', messages(c, typology, i, initial['text'], engineering), schema)
            if entry['finish_reason'] != 'stop':
                failure = {'kind': 'incomplete', 'call': entry['label'], 'reason': 'Revision output did not end normally'}
                break
            try:
                data = json.loads(entry['text']); validate(data, schema)
            except (ValueError, TypeError) as exc:
                failure = {'kind': 'invalid_output', 'call': entry['label'], 'reason': str(exc)}
                break
            native.append(data)
            if i == 1:
                engineering = expand_engineering(typology, data)
            else:
                lifecycle = expand_lifecycle(typology, data)
                selected_text = render(c, engineering, lifecycle, typology)
    checks = verify(selected_text, typology, c['scenario'])
    technical = technical_screens(engineering, lifecycle) if lifecycle else None
    r.update(original_response=initial['text'], final_response=selected_text,
        post_refinement_response=selected_text, controller_adjusted_response=selected_text,
        selected_draft_call='draft_2' if lifecycle else 'draft_0',
        final_checks=checks, verification_passed=passed(checks),
        refinements=len(r['calls']) - 1, accepted_refinements=2 if lifecycle else 0,
        technical_revision={'version': VERSION_CONTROLLER, 'source_version': VERSION,
            'native_selections': native, 'fields': [engineering, lifecycle],
            'complete': lifecycle is not None, 'semantic_expert_validation': False,
            'source_bound_fields_are_controller_assistance': True},
        technical_screens=technical, generation_failure=failure,
        transformations=([{'operation': 'expand_native_source_identifiers_and_render',
            'source': VERSION, 'manual_plan_edit': False,
            'maturity_targets_source': 'native draft_2; no controller increment'}] if lifecycle else []),
        status=failure['kind'] if failure else 'complete' if passed(checks) else 'verification_failed',
        last_generated_response=r['calls'][-1]['text'], ended_at=now(),
        input_tokens=sum(x['usage'].get('prompt_tokens', 0) or 0 for x in r['calls']),
        output_tokens=sum(x['usage'].get('completion_tokens', 0) or 0 for x in r['calls']),
        latency_seconds=sum(x['latency_seconds'] for x in r['calls']), cost=None,
        drafts=[{'call': x['label'], 'text': initial['text'] if i < 2 else selected_text,
            'raw_checks': verify(initial['text'] if i < 2 else selected_text, typology, c['scenario']),
            'response_kind': 'full_plan' if i == 0 else 'source_id_selection',
            'native_generation_text': x['text']} for i, x in enumerate(r['calls'])])
    write_json(file, r)
    return r
