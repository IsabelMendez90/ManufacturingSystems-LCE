"""Explicit controller changes, extracted stage views, and quoted maturity rationales."""
import re
import json
from .common import DIMENSIONS, SECTIONS
from .legacy_core import (parse_section, replace_section, build_kb_action_plan_section,
                          build_canonical_i5s_improvement_section)
from .knowledge import get_kb_entries
from .verification import maturity


def reconstruct(plan, typology, stages):
    history = []
    for section, replacement in [
        (SECTIONS[0], build_kb_action_plan_section(typology, stages)),
        (SECTIONS[1], build_canonical_i5s_improvement_section(typology))]:
        before = parse_section(plan, section)
        plan = replace_section(plan, section, replacement)
        history.append({'section': section, 'before': before, 'after': replacement,
                        'source': 'deterministic original v22 controller template',
                        'substantive_change': before != replacement})
    return plan, history


def kb_stage_views(typology, stages):
    mapping = {'Function': 'engineering_analysis_function',
               'Organization': 'engineering_synthesis_organization',
               'Information': 'engineering_synthesis_information',
               'Resource': 'engineering_synthesis_resource',
               'Performance': 'engineering_evaluation_performance'}
    return {s: {label: get_kb_entries(typology, s)[0][key] for label, key in mapping.items()}
            for s in stages}


def validate_views(data, stages):
    fields = {'Function', 'Organization', 'Information', 'Resource', 'Performance'}
    return isinstance(data, dict) and set(data) == set(stages) and all(
        isinstance(data[s], dict) and set(data[s]) == fields and
        all(v is None or isinstance(v, str) for v in data[s].values()) for s in stages)


def parse_views(text):
    """Accept raw JSON or one fenced JSON block without changing its substantive values."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        blocks = re.findall(r'```(?:json)?\s*\n?(.*?)```', text, re.I | re.S)
        if len(blocks) != 1:
            raise ValueError('Expected exactly one JSON object or fenced JSON block')
        return json.loads(blocks[0])


def rationales(plan, current):
    section = parse_section(plan, SECTIONS[-1])
    levels = maturity(section)
    out = {}
    for dim in DIMENSIONS:
        prefix = r'\s*(?:(?:\d+[.)]|[-*])\s*)?'
        match = re.search(rf'(?:^|\n){prefix}{dim}\s*:.*?(?=\n{prefix}(?:' + '|'.join(DIMENSIONS)
                          + r')\s*:|\Z)', section, re.I | re.S)
        out[dim] = {'current': current[dim], 'proposed': levels[dim],
                    'quoted_rationale': match.group(0).strip() if match else None,
                    'source': 'final plan, no automatic maturity uplift',
                    'evidence_status': 'proposed, unvalidated'}
    return out
