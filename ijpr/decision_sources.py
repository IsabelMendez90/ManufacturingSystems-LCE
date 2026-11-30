"""Versioned engineering candidates for the three typologies, never observed plant facts."""
from copy import deepcopy
from .fd_decision_sources import DECISIONS, RISKS, DIGITAL, EVIDENCE

VERSION = 'LCE-I5S-decision-candidates-2.0'

def sources_for(typology):
    if typology not in ('FD', 'PT', 'TT'):
        raise ValueError('Unknown typology')
    decisions, risks, digital = deepcopy(DECISIONS), deepcopy(RISKS), deepcopy(DIGITAL)
    if typology == 'PT':
        decisions['capacity_flow'] = {
            'inputs': 'Collect receiving-site demand/mix, product drawings, supplier interfaces, routes, cycle/setup times and available capacity.',
            'choices': [
                ('Compare sending/receiving product-process requirements and balance receiving-site workload before phased product transfer and ramp-up.',
                 'Require a product/process gap matrix, receiving-capacity calculations, supplier qualification evidence and human-approved ramp-up gates.'),
                ('Compare transfer sequence and receiving process alternatives using routing/capacity gaps before selecting a product qualification and ramp-up plan.',
                 'Require traceable product requirements, capacity/route comparisons, supplier readiness and qualification/control-plan evidence before transfer release.')]}
        risks['capacity_mismatch'] = (
            'Unverified receiving-site mix, routing or capacity assumptions may constrain the product-transfer ramp-up.',
            'Capacity gaps could cause queues, delivery disruption or premature product release.',
            'Compare sending/receiving requirements, verify workload/capacity and require staged product qualification before transfer release.')
        risks['layout_interface_hazard'] = (
            'Incomplete transfer of product, supplier or process-control requirements may leave receiving-site interfaces unqualified.',
            'Unresolved interfaces could cause nonconforming components, traceability loss or unsafe task changes.',
            'Review product/supplier handoff records, CTQ/control-plan linkage, task hazards and qualification evidence before human-approved ramp-up.')
    elif typology == 'TT':
        decisions['capacity_flow'] = {
            'inputs': 'Collect technology/equipment requirements, process windows, utilities/interfaces, cycle/setup times, availability and receiving capacity.',
            'choices': [
                ('Compare candidate equipment/process interfaces and capacity needs; qualify a bounded technology pilot before commissioning and ramp-up.',
                 'Require technology/process gap analysis, capacity/interface tests and reviewed SOP/control-plan qualification before commissioning approval.'),
                ('Compare technology transfer routes and integration dependencies; use a controlled equipment pilot before selecting the process plan and ramp-up sequence.',
                 'Require equipment/utility compatibility evidence, capacity checks, pilot acceptance tests and human-approved SOP/control-plan updates.')]}
        risks['capacity_mismatch'] = (
            'Unverified equipment cycle/setup time, availability or utility compatibility may invalidate the technology-transfer capacity assumption.',
            'Integration gaps could cause production interruption or unsuccessful commissioning.',
            'Collect process/equipment/interface evidence and test capacity/utility assumptions in a bounded qualification pilot before commissioning.')
        risks['layout_interface_hazard'] = (
            'Unreviewed equipment/control interfaces or changed process windows may bypass existing safeguards during technology integration.',
            'Interface faults could cause unsafe operation, process deviations or loss of OT traceability.',
            'Review machine/OT interfaces, test safeguards and qualify the process plan, SOP and control plan before human-approved commissioning.')
        digital[1] = {
            'use_case': 'Assess basic DAQ or PLC process-data capture during a technology pilot; consider SCADA integration and advisory AI only after validation.',
            'data_prerequisites': 'Require equipment/process signal definitions, calibration, timestamps, qualified operating limits and reviewed OT access.',
            'baseline_alternative': 'Compare manual pilot logs and basic DAQ with a potential SCADA dashboard before proposing prediction or AI.',
            'validation_and_defer_gate': 'Compare process qualification decisions against the baseline; defer integration/AI without valid data, benefit and tested fallback.'}
    return {'version': VERSION, 'typology': typology, 'decisions': decisions,
            'risks': risks, 'digital': digital, 'maturity_evidence': deepcopy(EVIDENCE)}
