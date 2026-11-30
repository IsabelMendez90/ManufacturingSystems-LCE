"""Model-generated additions with a narrow edit surface and unchanged verification."""
import json
import re
from .common import SECTIONS, TYPOLOGIES
from .legacy_core import parse_section, FIVE_S_PATTERNS
from .knowledge import get_kb_entries, load_kb
from .prompts import SYSTEM, bounded


def patch_spec(checks):
    """Only use additive patches when existing sections and maturity already pass."""
    if not checks['required_structure']['passed']:
        return None
    stages = [v.split(':', 1)[1] for v in checks['lce_stage_mentions']['violations']]
    dimensions = [v.split(':', 1)[1] for v in checks['i5s_cue_coverage']['violations']]
    typology = bool(checks['typology_action_consistency']['violations'])
    # Contradictory autonomous changes require a full-plan correction, not appended approval.
    if 'autonomous_change' in checks['human_governance']['violations']:
        return None
    if not stages and not dimensions and not typology:
        return None
    return {'stages': stages, 'i5s': dimensions, 'typology': typology}


def bound_choices(group, key, typology):
    """Bind allowed additions to the unchanged KB stage/dimension, never to generated labels."""
    if group == 'stages':
        entry = get_kb_entries(TYPOLOGIES[typology], key)[0]
        return {entry['core_activity']: entry['expected_deliverables_tollgates']}
    if group == 'i5s':
        kb, _ = load_kb()
        dim = kb['i5s_dimensions'][key]
        # Remediate the existing cue rule using only methods already in this dimension's KB.
        methods = list(dict.fromkeys(dim['representative_tools'] + dim['typical_cues']))
        methods = [method for method in methods if any(re.search(p, method, re.I) for p in FIVE_S_PATTERNS[key])]
        if not methods:
            raise ValueError('No frozen KB method satisfies the unchanged cue rule for ' + key)
        return {f'Review {method} for {key} requirements before adoption. Scope: {dim["definition"]}':
                [f'Draft {key} method-applicability and implementation-requirements review.'] for method in methods}
    if group == 'typology':
        return {e['core_activity']: e['expected_deliverables_tollgates']
                for e in get_kb_entries(TYPOLOGIES[typology])}
    raise ValueError('Unknown patch group')


def item_schema(group, key, typology):
    alternatives = []
    for activity, deliverables in bound_choices(group, key, typology).items():
        alternatives.append({'type': 'object', 'properties': {
            'activity': {'const': activity}, 'deliverable': {'type': 'string', 'enum': deliverables}},
            'required': ['activity', 'deliverable'], 'additionalProperties': False})
    return alternatives[0] if len(alternatives) == 1 else {'anyOf': alternatives}


def schema_for(spec, typology='FD'):
    groups = {}
    for group in ['stages', 'i5s']:
        if spec[group]:
            groups[group] = {'type': 'object', 'properties': {k: item_schema(group, k, typology) for k in spec[group]},
                             'required': spec[group], 'additionalProperties': False}
    if spec['typology']:
        groups['typology'] = item_schema('typology', None, typology)
    return {'type': 'object', 'properties': groups, 'required': list(groups), 'additionalProperties': False}


def prompt(config, typology, previous_plan, checks, spec):
    kb, manifest = load_kb()
    selected = spec['stages'] or config['scenario']['stages']
    entries = [{'stage': stage, 'activity': entry['core_activity'],
                'deliverables': entry['expected_deliverables_tollgates']}
               for stage in selected for entry in get_kb_entries(TYPOLOGIES[typology], stage)]
    dimensions = {dim: {k: kb['i5s_dimensions'][dim][k] for k in
                       ['definition', 'typical_cues', 'representative_tools']} for dim in spec['i5s']}
    scenario = dict(config['scenario']); scenario.pop('provenance', None)
    scenario['typology'] = TYPOLOGIES[typology]
    instruction = (
        'Return ONLY a JSON addition patch conforming to the response schema. '
        'The previous plan is read-only. Do not reproduce or replace it. Do not output section headings '
        'or maturity levels. Supply only the requested groups. For each requested stage or I5S dimension, '
        'write a relevant proposed engineering activity and a concrete proposed deliverable. '
        'For I5S actions use an appropriate concrete method from the supplied frozen knowledge. '
        'For stage additions, copy the activity and select a deliverable from that same stage. '
        'For I5S and typology additions, select an allowed activity-deliverable pair in the response schema. '
        'Do not invent or swap stage activities, methods across dimensions, or certifications. '
        'A method name by itself is not an activity. For typology, address the listed unmet activity cues. '
        'Use the activity and deliverable fields for every item. Treat every activity as a proposal '
        'requiring engineering review, not completed or validated work. '
        'Do not invent performance targets, deadlines, measurements, or operational authority. '
        'AI remains advisory and all controlled changes require human review and approval.')
    text = '\n\n'.join([instruction,
        'SCENARIO\n' + json.dumps(scenario, ensure_ascii=False, separators=(',', ':')),
        'FROZEN KB SOURCE\n' + manifest['sha256'],
        'RELEVANT STAGE KNOWLEDGE\n' + json.dumps(entries, ensure_ascii=False, separators=(',', ':')),
        'RELEVANT I5S KNOWLEDGE\n' + json.dumps(dimensions, ensure_ascii=False, separators=(',', ':')),
        '<READ_ONLY_PLAN>\n' + previous_plan + '\n</READ_ONLY_PLAN>',
        'REQUESTED GROUPS\n' + json.dumps(spec, ensure_ascii=False),
        'UNMET CONSTRAINTS\n' + json.dumps({k: v['findings'] for k, v in checks.items() if not v['passed']}, ensure_ascii=False),
        'Return the requested JSON additions only. Existing sections, sentences, and maturity values must remain untouched.'])
    return bounded([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}],
                   config['prompt_character_limit'])


def parse_patch(text, spec, typology='FD'):
    data = json.loads(text)
    expected = {k for k in ['stages', 'i5s'] if spec[k]} | ({'typology'} if spec['typology'] else set())
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError('Patch contains missing or unauthorized groups')
    def validate_item(value, group, key):
        if not isinstance(value, dict) or set(value) != {'activity', 'deliverable'}:
            raise ValueError('Patch item must contain exactly activity and deliverable')
        for text in value.values():
            if not isinstance(text, str) or len(text.strip()) < 8:
                raise ValueError('Empty or invalid patch item')
            if re.search(r'^\s*(?:#+\s*)?\[[^\]\n]+\]', text, re.M):
                raise ValueError('Patch cannot inject document section headings')
        choices = bound_choices(group, key, typology)
        if value['activity'] not in choices or value['deliverable'] not in choices[value['activity']]:
            raise ValueError('Patch activity/deliverable is not bound to its frozen KB stage or dimension')
    for group in ['stages', 'i5s']:
        if group in expected:
            if not isinstance(data[group], dict) or set(data[group]) != set(spec[group]):
                raise ValueError('Patch keys differ from requested deficits')
            for key, value in data[group].items():
                validate_item(value, group, key)
    if 'typology' in expected:
        validate_item(data['typology'], 'typology', None)
    return data


def apply_patch(plan, data):
    """Append only model-generated activities. Never change maturity or existing sections."""
    body = parse_section(plan, SECTIONS[0])
    if not body:
        raise ValueError('An additive patch requires an existing action-plan section')
    blocks = []
    for group in ['stages', 'i5s']:
        for key, value in data.get(group, {}).items():
            label = key if group == 'stages' else key + ' proposed action'
            blocks.append(f'{label}:\n  Proposed activity: {value["activity"].strip()}\n'
                          f'  Proposed deliverable: {value["deliverable"].strip()}')
    if 'typology' in data:
        value = data['typology']
        blocks.append('Typology-specific proposed activity:\n  ' + value['activity'].strip()
                      + '\n  Proposed deliverable: ' + value['deliverable'].strip())
    addition = '\n\n'.join(blocks)
    # Insert at the body end rather than replace_section, preserving every original byte.
    body_end = plan.find(body) + len(body)
    revised = plan[:body_end] + '\n\n' + addition + plan[body_end:]
    for section in SECTIONS[1:]:
        if parse_section(revised, section) != parse_section(plan, section):
            raise ValueError('Patch unexpectedly changed a protected section')
    return revised, {'operation': 'append_model_generated_constraint_patch',
                     'inserted_text': addition, 'source': 'recorded native JSON patch response',
                     'prior_content_deleted': False, 'maturity_modified': False}
