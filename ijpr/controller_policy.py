"""Enforce supplied governance policy without inventing engineering recommendations."""
import re
from .common import SECTIONS, GOVERNANCE_POLICY
from .legacy_core import parse_section, replace_section
from .verification import verify

GOVERNANCE = GOVERNANCE_POLICY


def apply_policy(plan, typology, scenario):
    repairs = []
    # Remove only identifiable private checking narration, retaining engineering activities.
    for match in reversed(list(re.finditer(r'[^.!?\n]+[.!?]?', plan))):
        if re.search(r'unmet constraints|verifier feedback|verification feedback|typology activity cues|private drafting|internal check', match.group(0), re.I):
            before = match.group(0)
            repairs.append({'operation': 'remove_private_checking_narration', 'before': before,
                            'after': '', 'source': 'private prompt/output boundary', 'applied': True})
            plan = plan[:match.start()] + plan[match.end():]
    checks = verify(plan, typology, scenario)
    if 'approval_missing' in checks['human_governance']['violations']:
        body = parse_section(plan, SECTIONS[0])
        if body:
            plan = replace_section(plan, SECTIONS[0], body.rstrip() + '\n\n' + GOVERNANCE)
        else:
            plan = plan.rstrip() + '\n\n' + GOVERNANCE
        repairs.append({'operation': 'enforce_supplied_human_approval_boundary', 'before': None,
                        'after': GOVERNANCE, 'source': 'common input constraint supplied to A/B/C/D',
                        'applied': True, 'engineering_recommendation_added': False})
    return plan, repairs
