"""Pure functions extracted from original v22. See source manifest.
Nomenclature in string literals normalized to I5S; logic retained.
"""
import re
from .knowledge import get_kb_entries

FIVE_S_PATTERNS = {'Social': ['\\bergonom', '\\bhuman factors?\\b', '\\bLMS\\b', '\\btraining\\b', '\\bco-creation\\b|\\bparticipatory\\b'], 'Sustainable': ['\\bLCA\\b', '\\bISO\\s?14001\\b', '\\bcarbon (footprint|accounting|intensity)\\b', '\\bcircular economy\\b|\\brecycl|\\breuse\\b', '\\brenewable\\b|\\benergy (audit|efficiency|management)\\b'], 'Sensing': ['\\bSCADA\\b', '\\bOPC[-\\s]?UA\\b|\\bMQTT\\b', '\\bDAQ\\b', '\\bIIoT\\b|\\bedge', '\\bcondition monitoring\\b'], 'Smart': ['\\bPLC\\b|\\bPID\\b', '\\bMES\\b|\\bMOM\\b', '\\bpredictive maintenance\\b', '\\bdigital twin', '\\boptimization\\b|\\bAPS\\b'], 'Safe': ['\\bISO\\s?45001\\b', '\\bISO\\s?13849\\b|\\bIEC\\s?61508\\b|\\bIEC\\s?62061\\b', '\\bFMEA\\b|\\bHAZOP\\b|\\bLOPA\\b', '\\bLOTO\\b', '\\bIEC\\s?62443\\b|\\bNIST\\b']}
REQUIRED_MATCHES_BY_LEVEL = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}

def find_5s_gaps(plan_text: str, target_levels: dict) -> list:
    text = plan_text or ''
    gaps = []
    for dim, target in target_levels.items():
        if target <= 0:
            continue
        pats = FIVE_S_PATTERNS.get(dim, [])
        hits = set((p for p in pats if re.search(p, text, re.IGNORECASE)))
        need = REQUIRED_MATCHES_BY_LEVEL.get(target, 1)
        if len(hits) < need:
            sample = [re.sub('\\\\b', '', p) for p in pats[:5]]
            gaps.append(f"{dim}: need ≥{need} concrete references; found {len(hits)}. Add: {', '.join(sample)}")
    return gaps

def find_lce_stage_gaps(plan_text: str, selected_stages: list) -> list:
    gaps = []
    if not selected_stages:
        return gaps
    text = plan_text or ''
    stage_keys = [s.split(':')[0].strip() for s in selected_stages]
    for stage in stage_keys:
        if not re.search(f'\\b{re.escape(stage)}\\b', text, flags=re.IGNORECASE):
            gaps.append(f'LCE stage not mentioned in plan: {stage}')
    return gaps

def parse_section(text, head):
    if not text:
        return ''
    header_any = re.compile('^\\s*(?:#+\\s*)?(?:\\*\\*)?\\[([^\\]]+)\\](?:\\*\\*)?\\s*$', re.MULTILINE)
    matches = list(header_any.finditer(text))
    if not matches:
        return ''
    target = head.strip().lower()
    idx = None
    for i, m in enumerate(matches):
        if m.group(1).strip().lower() == target:
            idx = i
            break
    if idx is None:
        return ''
    start = matches[idx].end()
    end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
    return text[start:end].strip()

def replace_section(text: str, head: str, new_body: str) -> str:
    """Replace a bracketed markdown section while preserving the rest of the LLM output."""
    if not text:
        return f'[{head}]\n{new_body}'.strip()
    header_any = re.compile('^\\s*(?:#+\\s*)?(?:\\*\\*)?\\[([^\\]]+)\\](?:\\*\\*)?\\s*$', re.MULTILINE)
    matches = list(header_any.finditer(text))
    target = head.strip().lower()
    for i, m in enumerate(matches):
        if m.group(1).strip().lower() == target:
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            return text[:start] + '\n' + (new_body or '').strip() + '\n' + text[end:]
    return text.rstrip() + f'\n\n[{head}]\n' + (new_body or '').strip()

def _selected_stage_name(action: str) -> str:
    return action.split(':', 1)[0].strip()

def _clean_fragment(value: str) -> str:
    """Clean a KB text fragment before composing raw-plan sentences."""
    value = str(value or '').strip()
    value = re.sub('\\s+', ' ', value)
    value = value.strip(' .;:\n\t')
    return value

def _join_items(items, max_items=5) -> str:
    """Join KB list items without trailing punctuation that creates double periods."""
    cleaned = []
    for item in (items or [])[:max_items]:
        item = _clean_fragment(item)
        if item:
            cleaned.append(item)
    return ', '.join(cleaned)

def build_kb_action_plan_section(system_type: str, selected_stages: list) -> str:
    """Build a detailed action-plan section from the frozen curated knowledge base.

    This repair/enrichment layer keeps the raw action plan aligned with the same
    frozen knowledge base used for Stage Views. For Facility Design it intentionally
    keeps facility-centred details in the raw plan so the exported output is not a
    short deliverable-only list.
    """
    lines = []
    for action in selected_stages or []:
        stage = _selected_stage_name(action)
        entries = get_kb_entries(typology=system_type, lce_stage=stage)
        if not entries:
            continue
        e = entries[0]
        deliverables = _join_items(e.get('expected_deliverables_tollgates'), max_items=5)
        tools = _join_items(e.get('representative_tools_methods'), max_items=5)
        analysis = _clean_fragment(e.get('engineering_analysis_function') or e.get('core_activity') or '')
        information = _clean_fragment(e.get('engineering_synthesis_information') or '')
        evaluation = _clean_fragment(e.get('engineering_evaluation_performance') or '')
        line = f'{stage}:\n  Action: {analysis}.\n  Key information/methods: {information}.\n  Representative methods/tools: {tools}.\n  Deliverables/tollgates: {deliverables}.\n  Evaluation: {evaluation}.'
        normalized_lines = []
        for ln in line.splitlines():
            stripped = re.sub('[ \\t]+', ' ', ln).strip()
            if re.match('^(Action|Key information/methods|Representative methods/tools|Deliverables/tollgates|Evaluation):', stripped):
                stripped = '  ' + stripped
            normalized_lines.append(stripped)
        line = '\n'.join(normalized_lines)
        line = re.sub('\\.\\.', '.', line).strip()
        lines.append(line)
    return '\n\n'.join(lines)

def build_canonical_i5s_improvement_section(system_type: str) -> str:
    """Deterministic I5S repair section used only when the LLM returns unlabeled
    Opportunity/Risk pairs. It preserves the benchmark-readable order and keeps
    human review as governance rather than as a risk source.
    """
    templates = {'Technology Transfer': {'Social': ('Cross-functional review sessions, operator-led SOP refinement, ergonomic checklists, and LMS-based operator training support human-centred technology transfer and equipment ramp-up.', 'Insufficient operator participation may reduce adoption; mitigate through participatory co-creation and governance review.'), 'Sustainable': ('Material selection through data sheets, resource-efficiency benchmarking, energy/process monitoring, and reuse/recycling planning improve lifecycle sustainability.', 'Limited lifecycle records or spreadsheet-only tracking may reduce sustainability visibility; mitigate through structured lifecycle records and auditable traceability.'), 'Sensing': ('IIoT condition monitoring, calibrated DAQ, and SCADA/OPC-UA data collection enhance equipment monitoring and process visibility.', 'Limited integration of thermocouples, limit switches, or legacy signals may reduce early defect detection; mitigate through structured data-collection logic.'), 'Smart': ('Digital-twin simulation, predictive maintenance, and MES/ERP data collection support technology-transfer decision support and lifecycle learning.', 'Limited PLC/MES integration may constrain optimization; AI outputs must remain decision support and require engineer review before operational changes.'), 'Safe': ('FMEA/HAZOP, LOTO planning, and commissioning safety checks support safe technology selection, equipment ramp-up, and decommissioning.', 'Incomplete validation evidence during installation qualification may require rework before safe operation approval.')}, 'Facility Design': {'Social': ('Participatory layout reviews, ergonomic assessment, human movement paths, and operator training support human-centred facility design.', 'Limited operator participation may delay identification of human-factor issues during commissioning and ramp-up.'), 'Sustainable': ('Energy/resource-aware layout, utility planning, sustainability criteria, and asset-recovery planning support lifecycle sustainability.', 'Missing utility or resource monitoring may limit environmental decision-making during facility operation.'), 'Sensing': ('SCADA/DAQ, calibrated sensors, condition monitoring, and data-flow requirements improve process and facility observability.', 'Insufficient sensing coverage may reduce visibility of equipment condition, utility use, or process readiness.'), 'Smart': ('Digital twins, capacity modelling, DES, MES/SCADA readiness, and scenario planning support smarter layout and ramp-up decisions.', 'Smart tools may lead to uncontrolled changes if outputs are used without human review, validation, and change control.'), 'Safe': ('Safety zones, FMEA/HAZOP, LOTO, ISO 45001 practices, and commissioning safety sign-off support formal risk control.', 'Incomplete safety lifecycle documentation may delay commissioning sign-off and facility readiness approval.')}, 'Product Transfer': {'Social': ('Workforce training, assembly-readiness checks, and operator feedback support human-centred product transfer.', 'Insufficient workforce preparation may reduce launch readiness and quality consistency.'), 'Sustainable': ('Disassembly, recycling, reuse, reverse logistics, and lifecycle documentation support circular product-transfer decisions.', 'Missing lifecycle records may reduce end-of-life traceability and recovery planning.'), 'Sensing': ('Traceability logs, inspection evidence, and quality-control data support product and supplier visibility.', 'Insufficient data capture may reduce defect detection and supplier-performance learning.'), 'Smart': ('Digital traceability, supplier scoring, and planning analytics support product-transfer decision support.', 'Unvalidated analytics may create poor sourcing or ramp-up decisions if not reviewed by engineers.'), 'Safe': ('Acceptance criteria, FMEA/HAZOP where relevant, LOTO, and launch safety checks support safe transfer and assembly readiness.', 'Incomplete launch-safety evidence may delay ramp-up approval.')}}
    data = templates.get(system_type, templates['Product Transfer'])
    blocks = []
    for dim in ['Social', 'Sustainable', 'Sensing', 'Smart', 'Safe']:
        opp, risk = data[dim]
        blocks.append(f'{dim}:\n  Opportunity: {opp}\n  Risk: {risk}')
    return '\n\n'.join(blocks)

def _regex_hit(text: str, patterns: list) -> bool:
    text = text or ''
    return any((re.search(p, text, flags=re.IGNORECASE) for p in patterns))

def _pick_reasons(plan_text: str, dim: str) -> list:
    """Return 1–2 evidence-based reasons for a dimension using deterministic keyword rules."""
    text = plan_text or ''
    rules = {'Social': [(['cross[-\\s]?functional', 'operator[-\\s]?led', 'SOP refinement', 'participatory'], 'Cross-functional review sessions and operator-led SOP refinement support human-centred transfer and ramp-up.'), (['ergonom', 'human[-\\s]?factors?', 'human movement'], 'Ergonomic assessments and human-factor actions support safer, more human-centred work design.'), (['training', 'LMS', 'workforce', 'operator'], 'Workforce training actions support skill development and more consistent shop-floor practice.'), (['co[-\\s]?creation', 'worker feedback', 'collaborative'], 'Participatory input supports worker engagement during requirements and launch activities.')], 'Sustainable': [(['ISO\\s?14001', 'waste', 'energy', 'carbon', 'resource use'], 'Environmental tracking actions support resource-use monitoring and sustainability management.'), (['LCA', 'life[-\\s]?cycle', 'material lifecycle', 'lifecycle tracking'], 'Lifecycle assessment or tracking actions support environmental decision-making across stages.'), (['circular', 'recycl', 'reuse', 'reverse[-\\s]?logistics', 'material recovery'], 'Recycling, reuse, or reverse-logistics actions support circular material recovery.')], 'Sensing': [(['SCADA', 'DAQ', 'OPC[-\\s]?UA', 'MQTT'], 'SCADA/DAQ connectivity supports more reliable real-time process visibility.'), (['IIoT', 'edge', 'sensor', 'condition monitoring', 'real[-\\s]?time'], 'Sensor and condition-monitoring actions improve equipment and process observability.'), (['thermocouple', 'limit switch', 'vision', 'inline inspection'], 'Process sensors and inspection devices strengthen monitoring of critical operations.')], 'Smart': [(['MES', 'MOM', 'APS', 'scheduling', 'optimization'], 'MES/MOM, APS, or optimization actions support smarter planning and scheduling decisions.'), (['predictive maintenance', 'digital twin', 'simulation'], 'Predictive maintenance and simulation actions support proactive production control.'), (['PLC', 'PID', 'automation', 'closed[-\\s]?loop'], 'Automation and control actions strengthen operational consistency and decision support.')], 'Safe': [(['ISO\\s?45001', 'occupational', 'health'], 'Occupational health and safety actions support a more formal safe-work system.'), (['commissioning safety', 'safety sign[-\\s]?off', 'safety validation', 'safety check', 'site acceptance'], 'Commissioning safety checks and sign-off support formal safety validation before launch.'), (['IEC\\s?61508', 'IEC\\s?62061', 'ISO\\s?13849', 'functional safety'], 'Functional-safety standards support risk control for equipment and automation.'), (['FMEA', 'HAZOP', 'LOPA', 'LOTO', 'risk assessment', 'risk review'], 'FMEA/HAZOP/LOPA or LOTO actions support hazard identification and mitigation.'), (['IEC\\s?62443', 'NIST', 'cyber', 'OT security'], 'Cybersecurity controls support safer cyber-physical manufacturing operations.')]}
    reasons = []
    for patterns, reason in rules.get(dim, []):
        if _regex_hit(text, patterns) and reason not in reasons:
            reasons.append(reason)
        if len(reasons) >= 2:
            break
    return reasons
