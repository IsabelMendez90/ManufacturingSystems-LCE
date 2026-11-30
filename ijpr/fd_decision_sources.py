"""Author-curated proposed FD decision pairs. No plant observations or achieved results."""
VERSION = 'FD-case-decision-source-1.1-compact-provisional'

# These choices are a protocol amendment, not additions to the immutable historical KB.
# Every method is paired with its appropriate acceptance evidence. Native selection is logged.
DECISIONS = {
 'capacity_flow': {
  'inputs': 'Collect unknown demand/mix, routes, cycle/setup times, shifts, availability, space and utilities.',
  'choices': [
   ('Balance routing workload against available time; compare bottleneck capacity, material-flow layouts and scheduling rules.',
    'Require traceable assumptions, workload/time calculations, layout alternatives and sensitivity review before layout approval.'),
   ('Compare scenario capacity balances first; justify simulation only for consequential queue, variability or routing interactions.',
    'Require capacity/flow alternatives; if simulation is justified, verify inputs and model behavior before approval.')]},
 'precision_quality': {
  'inputs': 'Collect unknown CTQs, drawing tolerances, material/routes, measurement uncertainty and calibration status.',
  'choices': [
   ('Derive inspection from CTQ/tolerance risk; assess gauge suitability, calibration, uncertainty and MSA before qualification.',
    'Require CTQ/inspection matrix, calibration/MSA and agreed qualification criteria. Capability needs stable data and specifications.'),
   ('Compare measurement access, tolerance and uncertainty needs; establish MSA and risk-based inspection before production release.',
    'Require measurement trials, calibration/MSA findings and CTQ/control-plan linkage. No capability claim without stable data.')]},
 'safety': {
  'inputs': 'Collect unknown machine tasks, access/energy sources, worker exposure and proposed OT assets/data flows.',
  'choices': [
   ('Consider ISO 45001 for occupational management only; separately assess machine safeguards and OT cybersecurity.',
    'Require hazard/safeguard traceability, isolation/protection tests, emergency/competence records and OT access/recovery review.'),
   ('Review ISO 45001 occupational applicability, machine risk reduction and OT threats separately; presume no certification.',
    'Require machine protection/isolation tests, emergency procedures and separate OT access/recovery tests before commissioning.')]},
 'people_environment': {
  'inputs': 'Collect unknown worker ergonomic/competence needs and bounded material, energy and waste inventories.',
  'choices': [
   ('Co-review ergonomic tasks/layout with workers; compare reuse/recycling from bounded inventories before considering LCA.',
    'Require worker decisions, ergonomic/competence records and traceable resource/recovery comparisons with inventory gaps.'),
   ('Review ergonomic alternatives and training; screen lifecycle reuse/recycling before committing to LCA or reduction targets.',
    'Require worker-reviewed alternatives, competence plans, inventory boundaries and recovery feasibility evidence; presume no savings.')]}}

RISKS = {
 'capacity_mismatch': (
    'Unverified mix or cycle/setup assumptions may undersize a bottleneck or misallocate buffers.',
    'Insufficient effective capacity could cause queues and missed delivery commitments.',
    'Collect route/time/availability evidence; compare capacity/flow alternatives under demand scenarios before layout release.'),
 'measurement_error': (
    'Inadequate measurement uncertainty or repeatability may misclassify a critical precision feature.',
    'False acceptance could release nonconforming components; false rejection could cause unnecessary rework.',
    'Link CTQs/tolerances to calibrated trials and MSA; require inspection and qualification evidence before release.'),
 'layout_interface_hazard': (
    'Unreviewed worker/material-flow or maintenance interfaces may expose personnel to collision, trapping or hazardous energy.',
    'Omitted interface and isolation needs could cause injury or unsafe maintenance access.',
    'Review layout task hazards with workers; verify separation, access and energy-isolation safeguards before commissioning.')}

DIGITAL = [
 {'use_case': 'Evaluate dimensional-inspection logging with DAQ; assess SCADA only if interfaces justify integration. AI remains conditional.',
  'data_prerequisites': 'Require CTQs/tolerances, calibration/uncertainty, part/batch identity, timestamps and data-access/suitability checks.',
  'baseline_alternative': 'Compare controlled manual inspection logs or basic DAQ with potential SCADA integration before considering AI.',
  'validation_and_defer_gate': 'Compare completeness, measurement validity and decision value. Defer integration/AI unless benefit and safe fallback are demonstrated.'},
 {'use_case': 'Evaluate bottleneck/queue observations with basic DAQ; assess SCADA interface needs before conditional advisory AI scheduling.',
  'data_prerequisites': 'Require validated routes, cycle/setup observations, shift/availability assumptions, timestamps, identity and data coverage.',
  'baseline_alternative': 'Compare reviewed spreadsheet capacity balances and manual/DAQ observations with a potential SCADA dashboard.',
  'validation_and_defer_gate': 'Test capacity/queue decisions against the baseline. Defer integration/AI without valid data, demonstrated benefit and safe fallback.'}]

EVIDENCE = {
 'Social': [
  'Document participation and competence gaps with worker representatives before assigning any demonstrated capability.',
  'Request assigned roles, training records and a reviewed ergonomic concern register.',
  'Require worker-participation decisions, competence-development records and ergonomic reviews with documented follow-up.',
  'Require repeated feedback/wellbeing reviews linked to implemented design decisions and follow-up records.',
  'Require joint worker-management design records and repeated evaluation of inclusion and wellbeing outcomes.'],
 'Sustainable': [
  'Document missing resource-stream and end-of-life responsibilities before assigning demonstrated capability.',
  'Request resource-stream inventory boundaries, responsible owners and an applicability review of environmental obligations.',
  'Require measured or traceable material/energy/waste baselines and assigned reduction/recovery actions with review records.',
  'Require bounded lifecycle tradeoff evidence and traceable reuse/recovery records informing design and procurement.',
  'Require verified lifecycle outcomes and repeated circular redesign decisions with supply-chain partner records.'],
 'Sensing': [
  'Document missing signal definitions and measurement procedures before assigning demonstrated acquisition capability.',
  'Request a signal list, measurement owners and tested local recording procedures.',
  'Require multi-signal acquisition tests, calibration/uncertainty records, timestamp checks and data traceability tests.',
  'Require verified cross-asset interfaces, timing/latency tests and evidence that data support defined feedback decisions.',
  'Require validated fusion/adaptive-acquisition trials, uncertainty/drift monitoring and lifecycle data-quality records.'],
 'Smart': [
  'Document missing decision logic and review responsibilities before assigning demonstrated digital capability.',
  'Request documented human decision rules, traceable basic digital records and approval responsibilities.',
  'Require defined digital-rule or bounded-control use cases, baseline comparisons, validation tests and human-approved limits/fallback.',
  'Require integrated predictive-support validation against a baseline, monitored operational results and tested fallback.',
  'Require adaptive-model optimization validation, drift monitoring, outcome evaluation and tested safe fallback with human approval.'],
 'Safe': [
  'Document hazard and responsibility gaps before assigning any demonstrated protective capability.',
  'Request preliminary task-based hazards, assigned responsibilities and reviewed basic safeguard records.',
  'Require hazard-to-safeguard traceability, machine/process protection tests, competence records and emergency/isolation procedure trials.',
  'Require integrated safety-monitoring tests, OT-risk review and tested incident response and recovery.',
  'Require lifecycle assurance reviews linking changed hazards/interfaces to protective-effectiveness evaluation and updated validation.']}
