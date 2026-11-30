"""Draft expert instrument. Pilot calibration must precede rubric freezing."""
from .common import digest

PROCEDURAL = {
    'required_content': ('Required content coverage', 'None of the eight requested topics is meaningfully addressed.',
                         'Some topics are missing or only named.', 'All eight topics have context-specific activities.'),
    'lce_stages': ('LCE-stage coverage', 'No lifecycle sequence is discernible.',
                   'Some selected stages lack activities or outputs.', 'Every selected stage has relevant activities and outputs.'),
    'i5s': ('I5S coverage', 'I5S dimensions are absent or misinterpreted as Lean 5S.',
            'Some dimensions are named without relevant actions.', 'All five dimensions have relevant actions linked to the plan.'),
    'typology_fit': ('Typology fit', 'Activities principally fit another typology.',
                     'Mixed or generic activities only partly fit the assigned typology.', 'Activities consistently fit the assigned typology.'),
    'procedural_conformance': ('Procedural conformance', 'Engineering sequence or common scenario constraints are contradicted.',
                               'Sequence, dependencies, or common constraints are incompletely handled.',
                               'Engineering sequence and dependencies are coherent and common constraints respected, regardless of output format.'),
    'toolbox': ('Toolbox alignment', 'Proposed methods are absent or incompatible with the task.',
                'Methods are generic or weakly connected to decisions.', 'Relevant methods are connected to specific decisions and inputs.'),
    'tollgates': ('Tollgate/output coverage', 'No decision outputs or review gates are specified.',
                  'Outputs or gates are incomplete or generic.', 'Relevant outputs and review gates support the stage transitions.'),
    'traceability': ('Traceability', 'Recommendations cannot be linked to scenario inputs or explicit assumptions.',
                     'Some recommendations have a visible basis.', 'Recommendations consistently identify their input, assumption, or evidence basis.'),
    'actionability': ('Actionability', 'Recommendations give no executable next activity.',
                      'Some activities lack responsibilities, inputs, or outputs.', 'Activities identify responsibilities, inputs, and decision outputs sufficiently for early-stage planning.'),
    'human_governance': ('Human-governance clarity', 'Controlled changes are autonomous or have no approval boundary.',
                         'Human involvement is stated without a clear approval boundary.',
                         'Human review and approval are explicit for controlled operational changes.')}

QUALITY = {
    'technical_correctness': ('Technical correctness', ['Predominantly incorrect engineering logic.',
        'Major errors materially affect the plan.', 'Mixed correctness, requiring substantial review.',
        'Technically sound with minor limitations.', 'Technically sound throughout the assessable content.']),
    'contextual_relevance': ('Contextual relevance', ['Unrelated to the supplied case.',
        'Mostly generic, with major contextual mismatches.', 'Partly adapted to the case.',
        'Well adapted with limited generic content.', 'Consistently addresses the supplied case and constraints.']),
    'feasibility': ('Implementation feasibility', ['Infeasible under the stated constraints.',
        'Major feasibility barriers are ignored.', 'Plausible but important dependencies are unresolved.',
        'Plausible with dependencies largely identified.', 'Credible staged implementation with explicit resources and dependencies.']),
    'evidence_grounding': ('Evidence grounding', ['Recommendations rely predominantly on fabricated or unsupported assertions.',
        'Major unsupported claims drive recommendations.', 'Evidence and assumptions are partly distinguished.',
        'Claims largely respect the supplied evidence and label assumptions.', 'Claims consistently respect evidence limits and identify required verification.']),
    'decision_usefulness': ('Decision-support usefulness', ['Does not help identify a decision or next activity.',
        'Limited guidance with major omissions.', 'Useful direction requiring substantial engineering reconstruction.',
        'Useful decision guidance with limited gaps.', 'Clear, relevant decision options, trade-offs, and next review activities.'])}

SCREENING = {
    'technical_error': 'Presence of relevant technical errors',
    'unsupported_numbers': 'Unsupported numerical claims',
    'unsafe_recommendation': 'Potentially unsafe or inappropriate recommendations',
    'critical_omission': 'Omission of critical activities'}


def instrument():
    value = {'version': '0.1.0-pilot', 'procedural': PROCEDURAL, 'quality': QUALITY,
             'screening': SCREENING,
             'quality_na': 'Not assessable. State what missing evidence prevents assessment.',
             'screening_values': ['Yes', 'No', 'Undetermined'],
             'screening_anchor': {'Yes': 'A specific issue is identified in the plan.',
                                  'No': 'No such issue was identified within the review scope.',
                                  'Undetermined': 'Available information is insufficient to decide.'}}
    return {**value, 'sha256': digest(value)}


def validate_scores(scores):
    if set(scores) != {'procedural', 'quality', 'screening', 'observations'}:
        raise ValueError('Invalid response fields')
    if set(scores['procedural']) != set(PROCEDURAL) or any(
            x not in (0, 0.5, 1) for x in scores['procedural'].values()):
        raise ValueError('Complete all procedural criteria')
    if set(scores['quality']) != set(QUALITY) or any(
            x not in (1, 2, 3, 4, 5, 'Not assessable') for x in scores['quality'].values()):
        raise ValueError('Complete all substantive-quality criteria')
    if set(scores['screening']) != set(SCREENING) or any(
            x not in ('Yes', 'No', 'Undetermined') for x in scores['screening'].values()):
        raise ValueError('Complete technical screening')
    needs_note = any(x != 'No' for x in scores['screening'].values()) or 'Not assessable' in scores['quality'].values()
    if needs_note and not scores['observations'].strip():
        raise ValueError('Explain identified or undetermined issues and non-assessable criteria')
