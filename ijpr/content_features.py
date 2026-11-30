"""Prespecified content families for diagnostic stability, not engineering quality scores."""
import re
from .common import DIMENSIONS, GOVERNANCE_POLICY

TOPICS = {
    'supply_chain': r'suppl(?:y.chain|ier)|vendor|procurement|sourcing',
    'production_planning': r'production.{0,20}(?:plan|schedul)|capacity.{0,15}(?:plan|model)|manufacturing strateg|batch schedul',
    'quality_control': r'quality.{0,20}(?:control|assur|inspect)|\bSPC\b|metrolog|inspection|control plan|first.article',
    'sensing': r'\bsensors?\b|data.{0,12}(?:capture|acquisition|collection)|\bDAQ\b|\bSCADA\b|\bIIoT\b|OPC.?UA|\bMQTT\b',
    'digital_ai': r'\bAI\b|\bMES\b|\bERP\b|digital twin|machine learning|predictive maintenance|\bAPS\b',
    'lifecycle_sustainability': r'\bLCA\b|life.cycle assess|sustainab|recycl|reuse|energy efficien|asset recovery|carbon',
    'safe_operation': r'safety|safe operat|\bFMEA\b|\bHAZOP\b|\bLOTO\b|ISO\s*45001|risk assess',
    'expected_maturity': r'(?:expected|proposed|increase|change).{0,45}(?:maturity|level)|(?:Social|Sustainable|Sensing|Smart|Safe)\s*:\s*[0-4]'}

RECOMMENDATIONS = {
    'supplier_qualification': r'supplier.{0,35}(?:audit|assess|evaluat|qualif|select)|vendor.{0,20}(?:assess|qualif)',
    'inventory_strategy': r'inventory|buffers?|\bWIP\b|stock levels',
    'capacity_planning': r'capacity|production.volume|demand forecast|production schedul',
    'layout_material_flow': r'layout|material.flow|storage area|human movement|utility rout',
    'quality_methods': r'\bSPC\b|inspection|metrolog|control plan|first.article|quality control',
    'data_capture': TOPICS['sensing'],
    'digital_integration': r'\bMES\b|\bERP\b|OPC.?UA|\bMQTT\b|IT/OT',
    'simulation_analytics': r'digital twin|simulation|\bDES\b|predictive maintenance|\bAPS\b|machine learning',
    'workforce_ergonomics': r'training|ergonom|operator readiness|human factors|participator',
    'environmental_management': r'\bLCA\b|life.cycle assess|ISO\s*14001|carbon|energy efficien|recycl',
    'safety_risk_review': r'\bFMEA\b|\bHAZOP\b|\bLOTO\b|risk assess|safety review|ISO\s*45001',
    'commissioning': r'commissi|site acceptance|installation qualification|ramp.up|calibrat',
    'end_of_life': r'decommissi|reverse logistics|asset recovery|reuse|reconfigur',
    'human_approval': r'human.{0,80}(?:review|approv)|human.approved'}

DELIVERABLES = {
    'requirements_brief': r'requirements? (?:brief|document|specification)|technical specification',
    'process_flow': r'process.flow (?:diagram|map)|process plan',
    'capacity_model': r'capacity (?:model|analysis|plan|assumption)',
    'layout_drawing': r'layout (?:drawing|plan|concept|design)|material.flow (?:map|diagram)',
    'supplier_record': r'supplier (?:assessment|audit|qualification|scorecard)|equipment shortlist',
    'control_documentation': r'control plan|\bSOPs?\b|inspection (?:plan|criteria|report)',
    'risk_assessment': r'risk (?:assessment|register|review)|\bFMEA\b|\bHAZOP\b',
    'commissioning_record': r'(?:commissioning|ramp.up) (?:plan|checklist|record|report)|acceptance (?:test|report)',
    'training_record': r'training (?:plan|record|program)|operator.readiness (?:review|check)',
    'lifecycle_record': r'asset inventory|decommissioning plan|reverse.logistics plan|lessons.learned|LCA report',
    'decision_gate': r'tollgate|review gate|approval gate|sign.off|readiness review'}


def features(text):
    # The known controller policy is not an engineering recommendation or topic contribution.
    text = text.replace(GOVERNANCE_POLICY, '')
    body = re.sub(r'^\s*(?:#+\s*)?\[[^\n\]]+\]\s*$', '', text, flags=re.M)
    groups = {}
    evidence = {}
    for name, patterns in [('topics', TOPICS), ('recommendations', RECOMMENDATIONS), ('deliverables', DELIVERABLES)]:
        groups[name] = []
        evidence[name] = {}
        for label, pattern in patterns.items():
            matches = list(re.finditer(pattern, body, re.I))
            if matches:
                groups[name].append(label)
                evidence[name][label] = [body[max(0, m.start()-55):min(len(body), m.end()+95)].strip()
                                         for m in matches[:2]]
    return {**groups, 'evidence': evidence,
            'method': 'Prespecified lexical concept families; mentions do not establish correct or equivalent recommendations'}


def proposed_maturity(text):
    """Extract explicit proposals only, including unconstrained A prose; never infer an uplift."""
    from .legacy_core import parse_section
    from .verification import maturity
    section = parse_section(text, 'Expected I5S Maturity')
    if section:
        return maturity(section)
    result = dict.fromkeys(DIMENSIONS)
    for dim in DIMENSIONS:
        values = []
        for line in text.splitlines():
            if not re.search(rf'\b{dim}\b', line, re.I):
                continue
            match = re.search(r'from\s+(?:level\s*)?[0-4]\s+to\s+(?:level\s*)?([0-4])(?!\d)', line, re.I)
            if match:
                values.append(int(match.group(1)))
        if len(values) == 1:
            result[dim] = values[0]
    return result
