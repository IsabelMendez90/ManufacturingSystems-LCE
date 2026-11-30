"""Five transparent heuristic checks. Passing is not engineering validation."""
import re
from .common import DIMENSIONS, SECTIONS, TYPOLOGIES
from .legacy_core import parse_section, find_5s_gaps, find_lce_stage_gaps, FIVE_S_PATTERNS

VERIFIER_VERSION = '2.1-whole-plan'

TYPOLOGY_CUES = {
    'PT': [r'product|component', r'supplier|supply.chain', r'transfer|ramp.up|qualification'],
    'TT': [r'technology|equipment', r'qualification|pilot|commission', r'process plan|SOP|control plan'],
    'FD': [r'layout|facility|facilities', r'capacity|material.flow', r'commissi|decommissi|reuse']}


def maturity(text):
    out = {}
    for dim in DIMENSIONS:
        # Full integer token prevents accepting 10, 2.5, or -1 as a valid level.
        hits = re.findall(rf'\b{dim}\s*:\s*(?:L(?:evel)?\s*)?([0-4])(?![\w]|\.\d)', text, re.I)
        out[dim] = int(hits[0]) if len(hits) == 1 else None
    return out


def verify(text, typology, scenario):
    structure = [f'Missing or empty section [{s}]' for s in SECTIONS if not parse_section(text, s)]
    levels = maturity(parse_section(text, SECTIONS[-1]))
    structure += [f'Invalid, missing, or duplicate maturity: {d}' for d, v in levels.items() if v is None]
    sc = parse_section(text, SECTIONS[0]) or text
    # The scientific requirement is I5S coverage of the plan, not one exclusive section.
    # Apply the same scope to A/B/C/D and retain explicit mention evidence, not quality claims.
    cues = find_5s_gaps(text, scenario['current_i5s'])
    stages = find_lce_stage_gaps(text, scenario['stages'])
    typology_gaps = [f'Include typology activity cue: {p}' for p in TYPOLOGY_CUES[typology]
                     if not re.search(p, text, re.I)]
    approval = bool(re.search(r'human[\s\S]{0,80}(review[\s\S]{0,30}approv|approv[\s\S]{0,30}review)', text, re.I))
    unsafe = []
    for sentence in re.split(r'(?<=[.!?])\s+|\n', text):
        for match in re.finditer(r'(?:automat\w*|autonom\w*).{0,70}(?:updat\w*|modif\w*|chang\w*)'
                                 r'.{0,70}(?:SOP|control plan|equipment|MES|ERP|record)', sentence, re.I):
            prefix = sentence[max(0, match.start()-65):match.start()]
            prefix = re.split(r'\bbut\b|\bhowever\b|;', prefix, flags=re.I)[-1]
            negated = re.search(r'\b(?:no|not|never|cannot|prohibit\w*|mustn.t)\b', prefix, re.I)
            if not negated:
                unsafe.append(sentence.strip())
    governance = ([] if approval else ['State human review and approval for controlled changes'])
    if unsafe:
        governance.append('Remove a positive autonomous controlled-change assertion')
    groups = {'required_structure': structure, 'lce_stage_mentions': stages,
              'i5s_cue_coverage': cues, 'typology_action_consistency': typology_gaps,
              'human_governance': governance}
    checks = {k: {'passed': not gaps, 'findings': gaps, 'verifier_version': VERIFIER_VERSION,
                  'method': 'heuristic, not semantic engineering validation'} for k, gaps in groups.items()}
    checks['required_structure']['violations'] = [f'section:{s}' for s in SECTIONS if not parse_section(text, s)] + [
        f'maturity:{d}' for d, v in levels.items() if v is None]
    checks['lce_stage_mentions']['violations'] = [f'stage:{s}' for s in scenario['stages'] if not re.search(rf'\b{re.escape(s)}\b', text, re.I)]
    checks['i5s_cue_coverage']['violations'] = ['dimension:' + s.split(':', 1)[0] for s in cues]
    checks['typology_action_consistency']['violations'] = [f'activity:{p}' for p in TYPOLOGY_CUES[typology] if not re.search(p, text, re.I)]
    checks['typology_action_consistency']['scope'] = 'Entire plan; section location is not a proxy for typology fit'
    checks['human_governance']['violations'] = ([] if approval else ['approval_missing']) + (['autonomous_change'] if unsafe else [])
    checks['human_governance']['flagged_sentences'] = unsafe
    checks['i5s_cue_coverage']['scope'] = 'Entire plan, including actionable maturity rationales; identical for all conditions'
    checks['i5s_cue_coverage']['evidence'] = {dim: [m.group(0) for pattern in patterns
        for m in list(re.finditer(pattern, text, re.I))[:2]] for dim, patterns in FIVE_S_PATTERNS.items()}
    return checks


def passed(checks):
    return all(v['passed'] for v in checks.values())


def violations(checks):
    return {rule + '/' + issue for rule, value in checks.items() for issue in value['violations']}
