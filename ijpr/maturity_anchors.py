"""Author-developed ordinal capability anchors, not a validated measurement scale."""
import json
from .common import DIMENSIONS

VERSION = 'I5S-capability-anchors-1.0-provisional'
# Each level describes an observable capability, never a tool name or automatic uplift.
ANCHORS = {
    'Social': [
        'No documented worker participation or competence process.',
        'Roles, basic training and ergonomic concerns are documented.',
        'Worker participation, competence development and ergonomic review are implemented and recorded.',
        'Worker feedback and wellbeing evidence routinely change system design with documented follow-up.',
        'Joint worker-management design is continuously evaluated for inclusion and wellbeing outcomes.'],
    'Sustainable': [
        'Resource use and end-of-life responsibilities are undocumented.',
        'Resource streams and applicable environmental obligations are identified.',
        'Material, energy and waste baselines support assigned reduction and recovery actions.',
        'Lifecycle tradeoffs and traceable reuse/recovery loops inform design and procurement.',
        'Verified lifecycle outcomes continuously inform circular-system redesign across partners.'],
    'Sensing': [
        'Observations are ad hoc with no documented measurement process.',
        'Local measurements have identified signals, owners and basic recording procedures.',
        'Multiple relevant signals have calibrated acquisition, timestamps and traceable quality checks.',
        'Integrated timely data and verified interfaces support feedback across assets or processes.',
        'Adaptive acquisition and fusion are validated for uncertainty, drift and lifecycle data quality.'],
    'Smart': [
        'Decisions are ad hoc without documented decision logic.',
        'Documented human decisions use basic digital records or simple advisory rules.',
        'Repeatable digital decision rules or bounded closed-loop control are validated for a defined use case.',
        'Integrated predictive decision support is validated against a baseline and monitored in operation.',
        'Adaptive model-based optimization is continuously evaluated for drift, outcomes and safe fallback.'],
    'Safe': [
        'Hazards, responsibilities and protective measures are undocumented.',
        'Preliminary hazards, responsibilities and basic safeguards are documented and reviewed.',
        'Risk-derived machine and process safeguards are verified with competence and emergency procedures.',
        'Integrated safety monitoring and OT-security risk management have tested response and recovery.',
        'Lifecycle safety assurance continuously evaluates changing hazards, interfaces and protective effectiveness.']}

RULES = ('Levels are cumulative capability descriptors, not certifications or tool rankings. '
         'This author-developed instrument is provisional and requires expert calibration. '
         'Current levels are stipulated scenario inputs, not independently verified baseline measurements. '
         'Select a conditional target 0-4 independently for each dimension. No automatic plus-one rule. '
         'The target is not achieved maturity. Identify the capability gap, prerequisite evidence and '
         'an accountable reviewer. Tool names, AI adoption and keywords alone never establish a level. '
         'Higher levels are not universally preferable. Human review and approval remain required at every level. '
         'Do not infer occupational, machine or cyber safety from a single standard or tool.')

def prompt_text():
    return VERSION + '\n' + RULES + '\n' + json.dumps(ANCHORS, separators=(',', ':'))

def anchor_id(dimension, level):
    if dimension not in DIMENSIONS or type(level) is not int or not 0 <= level <= 4:
        raise ValueError('Invalid maturity dimension/level')
    return f'{dimension}.L{level}'
