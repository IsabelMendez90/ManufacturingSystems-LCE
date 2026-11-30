"""Launch from experimental with streamlit run apps/expert_app.py."""
from pathlib import Path
import json
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from ijpr.common import read_json, TYPOLOGIES
from ijpr.evaluation import Store
from ijpr.rubric import instrument, PROCEDURAL, QUALITY, SCREENING

st.set_page_config(page_title='Manufacturing plan assessment')
st.title('Manufacturing plan assessment')
package_path = os.environ.get('I5S_RATER_PACKAGE')
database = os.environ.get('I5S_EVALUATION_DB')
if not package_path or not database:
    st.info('The study administrator must configure the rater package and assessment database.')
    st.stop()
package = read_json(Path(package_path) / 'plans.json')
store = Store(database)
rubric = instrument()
st.caption('Pilot calibration' if package['mode'] == 'pilot' else 'Independent assessment')
if 'rater' not in st.session_state:
    with st.form('login'):
        code = st.text_input('Evaluator code')
        token = st.text_input('Private invitation token', type='password')
        if st.form_submit_button('Sign in'):
            if store.authenticate(code, token):
                st.session_state.rater = code
                st.rerun()
            else:
                st.error('Invalid credentials')
    st.stop()
code = st.session_state.rater
if not store.profile(code):
    with st.form('profile'):
        role = st.text_input('Professional role and manufacturing expertise')
        years = st.number_input('Years of relevant experience', min_value=0, max_value=80)
        independence = st.checkbox('I am independent of the authorship and have no role in developing this system.')
        conflict = st.text_area('Potential conflicts of interest')
        if st.form_submit_button('Save professional profile'):
            if role.strip() and independence:
                store.profile(code, dict(role=role, years=years, independent=independence, conflicts=conflict))
                st.rerun()
            else:
                st.error('Provide your role and confirm independence.')
    st.stop()
order = store.order(code, package)
mine = store.mine(code, package)
pending = [p for p in order if not mine.get(p, {}).get('submitted')]
if not pending:
    st.success('Your assigned assessments have been submitted. Thank you.')
    st.stop()
plan_id = pending[0]
item = next(x for x in package['items'] if x['plan_id'] == plan_id)
st.caption(f'Plan {len(order) - len(pending) + 1} of {len(order)} | Anonymous identifier {plan_id}')
st.write('Typology', TYPOLOGIES.get(item['typology'], item['typology']))
scenario = {k: v for k, v in item['scenario'].items() if k != 'provenance'}
st.json(scenario)
st.text(item['text'])
saved = json.loads(mine[plan_id]['scores']) if plan_id in mine else {
    'procedural': {}, 'quality': {}, 'screening': {}, 'observations': ''}
responses = {'procedural': {}, 'quality': {}, 'screening': {}}


def autosave():
    values = {'procedural': {}, 'quality': {}, 'screening': {}, 'observations': ''}
    for dimension, criteria in [('procedural', PROCEDURAL), ('quality', QUALITY), ('screening', SCREENING)]:
        for key in criteria:
            widget = f'{plan_id}_{dimension}_{key}'
            values[dimension][key] = st.session_state.get(widget)
    values['observations'] = st.session_state.get(f'{plan_id}_observations', '')
    store.save(code, package, plan_id, rubric, values)


for dimension, criteria, options in [('procedural', PROCEDURAL, [0, 0.5, 1]),
                                     ('quality', QUALITY, [1, 2, 3, 4, 5, 'Not assessable']),
                                     ('screening', SCREENING, ['Yes', 'No', 'Undetermined'])]:
    st.subheader({'procedural': 'Procedural compliance', 'quality': 'Substantive recommendation quality',
                  'screening': 'Technical error screening'}[dimension])
    for key, desc in criteria.items():
        label = desc if dimension == 'screening' else desc[0]
        if dimension == 'procedural':
            st.caption(' | '.join(f'{score}: {anchor}' for score, anchor in zip(options, desc[1:])))
        elif dimension == 'quality':
            st.caption(' | '.join(f'{i + 1}: {anchor}' for i, anchor in enumerate(desc[1])))
        else:
            st.caption('Yes: specific issue identified. No: none identified. Undetermined: insufficient information.')
        old = saved[dimension].get(key)
        responses[dimension][key] = st.selectbox(label, options,
            index=options.index(old) if old in options else None,
            key=f'{plan_id}_{dimension}_{key}', on_change=autosave)
responses['observations'] = st.text_area('Observations and supporting excerpts',
    value=saved['observations'], key=f'{plan_id}_observations', on_change=autosave)
st.caption('Changes are saved automatically. Submitted assessments cannot be edited.')
if st.button('Submit assessment and continue'):
    try:
        store.save(code, package, plan_id, rubric, responses, submitted=True)
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))
