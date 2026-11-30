"""Load the byte-identical KB snapshot, never a web retrieval source."""
import re
from .common import ROOT, digest, read_json


def load_kb():
    path = ROOT / 'knowledge_base/v1.0.0.json'
    manifest = read_json(ROOT / 'knowledge_base/manifest.json')
    if digest(path.read_bytes()) != manifest['sha256']:
        raise ValueError('Frozen KB hash mismatch')
    data = read_json(path)
    if len(data['entries']) != 15:
        raise ValueError('Expected 15 typology-stage entries')
    return data, manifest


def get_kb_entries(typology=None, lce_stage=None):
    data, _ = load_kb()
    return [e for e in data['entries'] if (not typology or e['typology'] == typology)
            and (not lce_stage or e['lce_stage'] == lce_stage)]


def evidence(typology, stages):
    """Fixed field projection shared byte for byte by C and D."""
    fields = ('core_activity', 'engineering_analysis_function',
              'engineering_synthesis_organization', 'engineering_synthesis_information',
              'engineering_synthesis_resource', 'engineering_evaluation_performance',
              'representative_tools_methods', 'expected_deliverables_tollgates', 'i5s_cues')
    blocks = []
    for stage in stages:
        entries = get_kb_entries(typology, stage)
        if len(entries) != 1:
            raise ValueError(f'Missing or ambiguous KB entry: {typology}/{stage}')
        e = entries[0]
        blocks.append({'stage': stage, **{k: e[k] for k in fields}})
    import json
    text = json.dumps(blocks, ensure_ascii=False, separators=(',', ':'))
    return re.sub(r'(?<![A-Za-z0-9])(?:II5S|5S)(?![A-Za-z0-9])', 'I5S', text)
