"""LCE-I5S planning workbench.

Tab 1 shows the static evidence explorer published on GitHub Pages (single source of truth).
Tab 2 runs the frozen controller v1.0.1 live through OpenRouter. Live output is never evidence.
The expert assessment app lives under pages/.
"""
import json
import streamlit as st
import streamlit.components.v1 as components

import live

PAGES_URL = "https://isabelmendez90.github.io/ManufacturingSystems-LCE/"
SESSION_CAP = 3  # plans per browser session when the app's own key is used
DIMS = ["Social", "Sustainable", "Sensing", "Smart", "Safe"]
STAGES = ["Ideation", "Basic Development", "Advanced Development", "Launching", "End-of-Life"]
TYPOLOGIES = {"PT": "Product Transfer", "TT": "Technology Transfer", "FD": "Facility Design"}
WORKFLOWS = {"D": "D · structured controller (3 calls)", "C": "C · domain sources (1 call)",
             "B": "B · required format (1 call)", "A": "A · direct (1 call)"}
GUARDS = {"required_structure": "Structure", "lce_stage_mentions": "LCE stages", "i5s_cue_coverage": "I5S cues",
          "typology_action_consistency": "Typology cues", "human_governance": "Human governance"}

st.set_page_config(page_title="LCE-I5S planning workbench", layout="wide")
st.title("LCE-I5S manufacturing-system planning")
explorer, workbench = st.tabs(["Evidence explorer", "Live planning (not evidence)"])

with explorer:
    st.caption(f"Frozen records, read-only. Also available directly at {PAGES_URL}")
    if hasattr(st, "iframe"):
        st.iframe(PAGES_URL, height=1150)
    else:  # older Streamlit
        components.iframe(PAGES_URL, height=1150, scrolling=True)

with workbench:
    st.warning("Live output is produced by a free hosted model and is **never part of the reported evidence**. "
               "The controller code is the frozen v1.0.1; only the inference endpoint differs from the local runs. "
               "Free endpoints may log prompts. Do not enter confidential information.")
    left, right = st.columns([1, 1.25])
    with left:
        preset = st.selectbox("Starting scenario", list(live.PRESETS))
        base = live.PRESETS[preset]
        sc = dict(base["scenario"])
        sc["objective"] = st.text_area("Objective", sc["objective"], height=90)
        a, b = st.columns(2)
        sc["industry"] = a.text_input("Industry", sc["industry"])
        sc["company_type"] = b.text_input("Company type", sc["company_type"])
        sc["role"] = a.text_input("User role", sc["role"])
        plan_subject = b.text_input("Plan subject (rendered heading in D)", base["plan_subject"])
        sc["case_data"] = st.text_area("Case data (product, BOM, processes, open inputs)", sc.get("case_data", ""),
                                       height=150, max_chars=1500,
                                       help="State only documented facts. Missing tolerances or open inputs should be declared as such.")
        if not sc["case_data"]:
            sc.pop("case_data")
        sc["stages"] = st.multiselect("LCE stages", STAGES, default=sc["stages"])
        st.markdown("**Current I5S levels** (stipulated unless you hold evidence)")
        cols = st.columns(5)
        sc["current_i5s"] = {d: cols[i].number_input(d, 0, 4, int(sc["current_i5s"][d]), key="lvl" + d)
                             for i, d in enumerate(DIMS)}
        sc["documents"] = []
        sc.pop("provenance", None)
    with right:
        typ = st.radio("Typology", list(TYPOLOGIES), format_func=lambda k: f"{k} · {TYPOLOGIES[k]}", horizontal=True)
        wf = st.radio("Workflow", list(WORKFLOWS), format_func=WORKFLOWS.get, horizontal=True)
        model = st.selectbox("Model (fixed, recorded)", list(live.MODELS), format_func=live.MODELS.get)
        c1, c2 = st.columns(2)
        seed = c1.number_input("Seed", 0, 10**9, 42001)
        reasoning = c2.checkbox("Enable model reasoning", value=False,
                                help="Off by default, as in the frozen runs. Reasoning tokens count toward the output budget.")
        user_key = st.text_input("Your OpenRouter key (optional)", type="password",
                                 help="Used only for this session and never stored. Without it the app key is used, with a per-session cap.")
        try:
            app_key = st.secrets.get("OPENROUTER_API_KEY", "")
        except Exception:  # no secrets file configured
            app_key = ""
        key = user_key or app_key
        used = st.session_state.setdefault("plans_on_app_key", 0)
        if not user_key:
            st.caption(f"App key: {max(0, SESSION_CAP - used)} of {SESSION_CAP} plans left in this session. "
                       "Free models allow 20 requests per minute and a small daily allowance shared by all visitors.")
        disabled = not key or (not user_key and used >= SESSION_CAP) or not sc["stages"]
        if st.button("Generate plan", type="primary", disabled=disabled):
            try:
                with st.spinner("Calling the model through the frozen controller..."):
                    rec = live.run(key, model, sc, typ, wf, plan_subject=plan_subject, seed=int(seed), reasoning=reasoning)
                if not user_key:
                    st.session_state["plans_on_app_key"] = used + 1
                st.session_state["last"] = rec
            except live.LiveError as e:
                st.error(str(e))
            except ValueError as e:
                st.error(f"Input rejected by the controller: {e}")
        if not key:
            st.info("No OpenRouter key is configured. Paste your own key to run a plan.")

    rec = st.session_state.get("last")
    if rec:
        st.divider()
        st.subheader(f"{rec['condition']} · {rec['typology']} · {rec['status']}")
        models = sorted({c.get('returned_model') or '?' for c in rec['calls']})
        st.caption(f"Returned model: {', '.join(models)} · calls: {len(rec['calls'])} · "
                   f"schema modes: {', '.join(c['schema_mode'] for c in rec['calls'])} · controller {rec['controller_code_sha256'][:12]}")
        if rec["failure"]:
            st.error(f"Recorded failure: {rec['failure']}. The final text is the initial draft, as in the frozen protocol.")
        g = rec.get("final_checks", {})
        st.markdown(" · ".join(f"{GUARDS[k]} {'✅' if g.get(k, {}).get('passed') else '❌'}" for k in GUARDS)
                    + "  \n*Lexical heuristics, not engineering validation.*")
        t1, t2, t3 = st.tabs(["Final plan", "Native model output", "Record (JSON)"])
        t1.text(rec["final_response"])
        with t2:
            for c in rec["calls"]:
                with st.expander(f"{c['label']} · finish {c['finish_reason']} · {c['latency_s']} s"):
                    st.text(c["text"])
        with t3:
            st.download_button("Download record", json.dumps(rec, ensure_ascii=False, indent=1),
                               file_name=f"live_{rec['condition']}_{rec['typology']}.json", mime="application/json")
            st.json({k: v for k, v in rec.items() if k not in ("calls", "final_response")}, expanded=False)
