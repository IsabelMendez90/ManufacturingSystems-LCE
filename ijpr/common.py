from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
DIMENSIONS = ('Social', 'Sustainable', 'Sensing', 'Smart', 'Safe')
TYPOLOGIES = {'PT': 'Product Transfer', 'TT': 'Technology Transfer', 'FD': 'Facility Design'}
STAGES = ('Ideation', 'Basic Development', 'Advanced Development', 'Launching', 'End-of-Life')
SECTIONS = ('Supply Chain Configuration & Action Plan', 'Improvement Opportunities & Risks',
            'Digital/AI Next Steps', 'Expected I5S Maturity')
GOVERNANCE_POLICY = ('AI provides decision support only. Changes to SOPs, control plans, equipment '
                     'parameters, supplier status, production settings, MES/ERP records, or operational '
                     'records require human review and approval before implementation.')


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    data = value if isinstance(value, bytes) else json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
