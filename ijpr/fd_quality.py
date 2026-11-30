"""Bounded FD technical revision. Native model fields remain independently auditable."""
import json
import re
from .common import SECTIONS, DIMENSIONS, GOVERNANCE_POLICY, TYPOLOGIES, now, write_json
from .maturity_anchors import ANCHORS, VERSION, prompt_text, anchor_id
from .knowledge import get_kb_entries
from .prompts import bounded, SYSTEM
from .verification import verify, passed
from .content_features import features
from .fd_decision_sources import DECISIONS, RISKS, DIGITAL, EVIDENCE, VERSION as SOURCE_VERSION

VERSION_QUALITY = 'FD-decision-packages-2.0-source-bound'
def obj(fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}

def string():
    # A hard character ceiling forced grammatically incomplete native explanations.
    return {'type': 'string', 'minLength': 12}

def schemas():
    packages = {}
    for name, source in DECISIONS.items():
        packages[name] = {'anyOf': [obj({'missing_inputs': {'const': source['inputs']},
            'decision_method': {'const': method}, 'acceptance_evidence': {'const': evidence},
            'case_reason': string(), 'reviewer': string()}) for method, evidence in source['choices']]}
    risks = obj({name: obj({'hazard_or_failure': {'const': values[0]}, 'consequence': {'const': values[1]},
        'mitigation': {'const': values[2]}, 'verification_owner': string()}) for name, values in RISKS.items()})
    engineering = obj({'packages': obj(packages), 'risks': risks,
        'digital': {'anyOf': [obj({**{k: {'const': v} for k, v in choice.items()},
            'case_reason': string(), 'reviewer': string()}) for choice in DIGITAL]}})
    maturity = obj({d: {'anyOf': [obj({'target': {'const': level},
        'capability_gap': {'const': f'The scenario does not verify {d} level {level} capability. This target remains conditional on the evidence gates.'},
        'case_reason': string(), 'target_evidence': {'const': EVIDENCE[d][level]},
        'prerequisite_evidence': {'const': EVIDENCE[d][max(0, level-1)]}, 'reviewer': string()})
        for level in range(5)]} for d in DIMENSIONS})
    stages = obj({s: obj({'decision_gate': string(), 'reviewer': string()}) for s in
                  ['Ideation', 'Basic Development', 'Advanced Development', 'Launching', 'End-of-Life']})
    return engineering, obj({'stages': stages, 'maturity': maturity})

def messages(c, phase, baseline, engineering=None):
    scenario = dict(c['scenario']); scenario.pop('provenance', None)
    shared = ('Revise the deficient FD draft through the requested structured fields only. '
        'All actions and evidence below are proposed, not completed work. Plant-specific inputs are unknown. '
        'Request missing data; do not assert existing measurements, infrastructure, contracts or achieved benefits. '
        'Do not invent numbers, acceptance thresholds, deadlines or mandatory certifications. '
        'Use minified JSON and concise phrases, usually 8-12 words for free fields. No placeholder, postponed risk assessment or circular maturity rationale. '
        'All operational changes require human review and approval. Return only schema-valid JSON.\n')
    if phase == 1:
        task = ('ENGINEERING REVISION\nThe response schema provides author-curated candidate method/evidence pairs, '
            'potential risks and digital alternatives. They are proposals, not plant facts. Select a method/evidence pair '
            'for each package and one digital alternative. Do not combine a method with another method\'s evidence. '
            'The case_reason field must explain WHY that choice is appropriate for a small precision-component manufacturer '
            'with unknown operating data. State a meaningful limitation or selection condition rather than copying the task. '
            'Risk verification_owner must identify the role and how the mitigation will be checked. '
            'Reviewers are proposed accountable roles, not actual named staff. No default AI adoption. '
            'Allowed source version ' + SOURCE_VERSION)
    else:
        task = ('LCE AND MATURITY REVISION\n' + prompt_text() +
            '\nFor each maturity dimension choose a conditional target consistent with the revised work packages. '
            'The schema binds target and lower-level evidence to the selected anchor. '
            'In case_reason explain WHY this target is appropriate given the chosen engineering methods and unknown plant data. '
            'Never assert that level-0 conditions are observed, since baseline 1 is stipulated and unverified. '
            'Do not claim a level is already achieved. Retaining current level is permissible. '
            'For each LCE stage give a case-specific acceptance/review gate and responsible engineering role. '
            'Launching requires installation/commissioning and control-plan qualification evidence. '
            'End-of-Life requires reuse, isolation/decommissioning and recovery decision evidence.\n'
            + 'STAGE SOURCE\n' + json.dumps([{ 'stage': e['lce_stage'], 'activity': e['core_activity'],
                'deliverables': e['expected_deliverables_tollgates']} for e in get_kb_entries(TYPOLOGIES['FD'])], separators=(',', ':'))
            + '\nREVISED DECISION PROJECTION\n' + json.dumps({
                'methods': {k: v['decision_method'] for k, v in engineering['packages'].items()},
                'digital_use_case': engineering['digital']['use_case']}, separators=(',', ':')))
    # The baseline is context, not protected prose. Replacements are explicitly authorized.
    text = shared + '\nSCENARIO\n' + json.dumps(scenario, separators=(',', ':')) + '\n' + task
    if phase == 1:
        text += '\nDEFICIENT DRAFT TO REVISE\n' + baseline
    return bounded([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}], c['prompt_character_limit'])

def validate(data, schema):
    """Validate locally too. Do not trust schema-constrained decoding alone."""
    if 'const' in schema:
        if type(data) is not type(schema['const']) or data != schema['const']:
            raise ValueError('Field differs from its bound source or target anchor')
        return
    if 'enum' in schema:
        if not any(type(data) is type(value) and data == value for value in schema['enum']):
            raise ValueError('Field is not an authorized source identifier')
        return
    if 'anyOf' in schema:
        for alternative in schema['anyOf']:
            try:
                validate(data, alternative)
                return
            except ValueError:
                continue
        raise ValueError('No authorized source-bound method/evidence or anchor/evidence pair')
    t = schema.get('type')
    if t == 'object':
        if not isinstance(data, dict) or set(data) != set(schema['required']):
            raise ValueError('Missing or unauthorized technical fields')
        for k, v in data.items():
            validate(v, schema['properties'][k])
    elif t == 'array':
        if not isinstance(data, list) or not schema['minItems'] <= len(data) <= schema['maxItems']:
            raise ValueError('Invalid risk register size')
        for item in data: validate(item, schema['items'])
    elif t == 'integer':
        if type(data) is not int or not schema['minimum'] <= data <= schema['maximum']:
            raise ValueError('Invalid maturity target')
    elif t == 'string':
        if not isinstance(data, str) or not schema['minLength'] <= len(data.strip()) <= schema.get('maxLength', float('inf')):
            raise ValueError('Invalid technical field length')
        if re.search(r'\n|\[[^\]]+\]|\b(?:TBD|to be determined|subsequent stages|will be addressed)\b', data, re.I):
            raise ValueError('Placeholder or section injection in technical field')

def render(c, engineering, lifecycle, typology='FD'):
    lines = [f'[{SECTIONS[0]}]',
        'Proposed ' + TYPOLOGIES[typology] + ' plan for ' + c.get('plan_subject', 'precision component manufacturing') + '. All plant-specific inputs remain unverified.',
        'Supply chain configuration requires supplier capability and component qualification evidence, reviewed with process requirements.',
        GOVERNANCE_POLICY]
    for stage, item in lifecycle['stages'].items():
        entry = get_kb_entries(TYPOLOGIES[typology], stage)[0]
        lines += [stage + ':', 'KB reference activity (proposal): ' + entry['core_activity'],
            'Gate evidence required: ' + item['decision_gate'], 'Review owner: ' + item['reviewer']]
    for key, item in engineering['packages'].items():
        lines += ['Work package ' + key + ' (proposed):'] + [k.replace('_', ' ') + ': ' + v for k, v in item.items()]
    lines += [f'[{SECTIONS[1]}]', 'Preliminary qualitative risks. Likelihood and numerical severity are not established.']
    for i, item in enumerate(engineering['risks'].values(), 1):
        lines += [f'Risk {i}:'] + [k.replace('_', ' ') + ': ' + v for k, v in item.items()]
    lines += [f'[{SECTIONS[2]}]'] + [k.replace('_', ' ') + ': ' + v for k, v in engineering['digital'].items()]
    lines += [f'[{SECTIONS[3]}]',
        'Conditional proposed targets, not achieved maturity. Baseline levels are stipulated, not measured. Instrument ' + VERSION + '.']
    for d, item in lifecycle['maturity'].items():
        level = item['target']
        lines += [f'{d}: {level}', f'Anchor {anchor_id(d, level)}: ' + ANCHORS[d][level],
            'Stipulated current level: ' + str(c['scenario']['current_i5s'][d]),
            'Capability gap: ' + item['capability_gap'], 'Prerequisite evidence required: ' + item['prerequisite_evidence'],
            'Target evidence required: ' + item['target_evidence'],
            'Target rationale: ' + item['case_reason'],
            'Accountable reviewer: ' + item['reviewer']]
    return '\n\n'.join(lines)

def technical_screens(engineering, lifecycle):
    """Necessary content screens, explicitly not sufficient semantic validation."""
    packages = engineering['packages']
    texts = {k: json.dumps(v) for k, v in packages.items()}
    checks = {
        'capacity_inputs_and_decision': all(re.search(p, texts['capacity_flow'], re.I) for p in
            ['demand|mix', 'cycl|setup|routing', 'capacity|bottleneck|flow|layout']),
        'precision_measurement_basis': all(re.search(p, texts['precision_quality'], re.I) for p in
            ['CTQ|toleranc|specification', 'calibr|uncertainty|MSA|measurement', 'inspect|qualif|accept']),
        'separate_safety_scopes': all(re.search(p, texts['safety'], re.I) for p in
            ['occupational|45001', 'machin', 'cyber|OT']),
        'digital_baseline_and_gate': all(len(engineering['digital'][k]) >= 12 for k in
            ['baseline_alternative', 'data_prerequisites', 'validation_and_defer_gate']),
        'distinct_preliminary_risks': len({r['hazard_or_failure'].strip().lower() for r in engineering['risks'].values()}) == 3,
        'all_targets_have_evidence_and_owner': all(all(len(v[k]) >= 12 for k in
            ['capability_gap', 'target_evidence', 'prerequisite_evidence', 'reviewer']) for v in lifecycle['maturity'].values())}
    return {'version': VERSION_QUALITY, 'passed': all(checks.values()), 'checks': checks,
        'scope': 'Required fields and limited content heuristics only. Expert semantic validation remains pending.'}

def execute(c, job, out, r, call, file):
    from .prompts import build
    original = call('draft_0', build(c, 'D', 'FD'))
    if original['finish_reason'] != 'stop':
        raise ValueError('Initial FD draft truncated; no silent replacement')
    native = []
    for i, schema in enumerate(schemas(), 1):
        entry = call(f'draft_{i}', messages(c, i, original['text'], native[0] if native else None), schema)
        if entry['finish_reason'] != 'stop':
            raise ValueError('Structured technical revision truncated')
        data = json.loads(entry['text']); validate(data, schema); native.append(data)
    final = render(c, *native)
    checks = verify(final, 'FD', c['scenario'])
    technical = technical_screens(*native)
    drafts = []
    for i, text in enumerate([original['text'], original['text'], final]):
        ch = verify(text, 'FD', c['scenario'])
        drafts.append({'call': f'draft_{i}', 'text': text, 'checked_text': text, 'checks': ch,
            'raw_checks': ch, 'accepted': i == 2, 'generation_performed': True,
            'response_kind': 'full_plan' if i == 0 else 'structured_technical_revision',
            'native_generation_text': r['calls'][i]['text'], 'content_features': features(text), 'policy_repairs': []})
    r.update(original_response=original['text'], final_response=final, post_refinement_response=final,
        checked_text=final, controller_adjusted_response=final, drafts=drafts, final_checks=checks,
        verification_passed=passed(checks), refinements=2, accepted_refinements=2, selected_draft_call='draft_2',
        technical_revision={'version': VERSION_QUALITY, 'fields': native, 'schema_checks_passed': True,
            'semantic_expert_validation': False, 'maturity_instrument': VERSION,
            'decision_source': SOURCE_VERSION,
            'source_bound_fields_are_controller_assistance': True},
        technical_screens=technical,
        transformations=[{'operation': 'render_model_generated_technical_fields',
            'source_calls': ['draft_1', 'draft_2'], 'replaced_sections': list(SECTIONS),
            'fixed_content': 'headings, labels, governance, frozen KB activities, anchor descriptors and schema-bound method/evidence/risk choices',
            'manual_plan_edit': False, 'maturity_targets_source': 'native draft_2 JSON; never incremented by controller'}],
        last_generated_response=r['calls'][-1]['text'], ended_at=now(),
        status=('verification_failed' if not passed(checks) else 'complete' if technical['passed'] else 'technical_screen_failed'),
        input_tokens=sum(x['usage'].get('prompt_tokens', 0) for x in r['calls']),
        output_tokens=sum(x['usage'].get('completion_tokens', 0) for x in r['calls']),
        latency_seconds=sum(x['latency_seconds'] for x in r['calls']), cost=None)
    write_json(file, r)
    return r
