"""LCE-I5S planning workbench.

Tab 1  Micro-machine assistant: role-adaptive questions about any part, grounded on the bill of
       materials, the case summary and the frozen run-2 plans (human digital twin demonstrator).
Tab 2  Evidence explorer: the static GitHub Pages site (single source of truth for the frozen runs).
Tab 3  Live planning: the frozen controller v1.0.1 run through OpenRouter.
Nothing produced live is part of the reported evidence.
"""
import json
import urllib.parse

import streamlit as st
import streamlit.components.v1 as components

import live

PAGES_URL = "https://isabelmendez90.github.io/ManufacturingSystems-LCE/"
SESSION_CAP_PLANS = 3
SESSION_CAP_QUESTIONS = 12
DIMS = ["Social", "Sustainable", "Sensing", "Smart", "Safe"]
STAGES = ["Ideation", "Basic Development", "Advanced Development", "Launching", "End-of-Life"]
TYPOLOGIES = {"PT": "Product Transfer", "TT": "Technology Transfer", "FD": "Facility Design"}
WORKFLOWS = {"D": "D · structured controller (3 calls)", "C": "C · domain sources (1 call)",
             "B": "B · required format (1 call)", "A": "A · direct (1 call)"}
GUARDS = {"required_structure": "Structure", "lce_stage_mentions": "LCE stages", "i5s_cue_coverage": "I5S cues",
          "typology_action_consistency": "Typology cues", "human_governance": "Human governance"}
STARTERS = {
    "Manufacturing systems engineer": "How does this part affect assembly sequence and capacity for small batches?",
    "Quality engineer": "What must be verified before this part can be accepted?",
    "Supply-chain analyst": "Make or buy for this part, and what supplier evidence is needed?",
    "Safety and compliance engineer": "Which hazards or compliance questions are open for this part?",
    "Plant manager": "What blocks the next stage gate for this part, and who must provide it?",
}


def frame(url, height):
    if hasattr(st, "iframe"):
        st.iframe(url, height=height)
    else:  # older Streamlit
        components.iframe(url, height=height, scrolling=True)


def api_key_box(key_suffix):
    user_key = st.text_input("Your OpenRouter key (optional)", type="password", key="key_" + key_suffix,
                             help="Used only in this session and never stored. Without it, the app key is used with a session cap.")
    try:
        app_key = st.secrets.get("OPENROUTER_API_KEY", "")
    except Exception:  # no secrets file configured
        app_key = ""
    return user_key, (user_key or app_key)


st.set_page_config(page_title="LCE-I5S micro-machine workbench", layout="wide")
st.title("LCE-I5S manufacturing-system planning")
st.caption("Interactive companion to the manuscript. Micro-machine design property of Dr. Arturo Molina, shown with his permission.")
assistant, explorer, workbench = st.tabs(["Micro-machine assistant", "Evidence explorer", "Live planning"])

# ---------------------------------------------------------------- assistant
with assistant:
    rows = live.bom_rows()
    labels = [f"{r['name']}  ·  {r['qty']} unit(s)  ·  {r['bbox_L_mm']} mm" for r in rows]
    left, right = st.columns([1.15, 1])
    with right:
        idx = st.selectbox("Part", range(len(rows)), format_func=labels.__getitem__,
                           index=next(i for i, r in enumerate(rows) if r["step_name"] == "Screw_FoodExtruder"))
        part = rows[idx]
        c1, c2 = st.columns(2)
        role = c1.selectbox("Your role", list(live.ROLES))
        default_lens = {"Product Transfer": 0, "Technology Transfer": 1, "Product and Technology Transfer": 1}[part["typology_role"]]
        lens = c2.selectbox("Planning lens", list(live.LENS), index=default_lens,
                            help="Which frozen run-2 plan (workflow D) the answer may draw on.")
        with st.container(border=True):
            st.markdown(f"**{part['name']}**  \n{part['module']} · {part['typology_role']}")
            st.markdown(f"{part['make_buy']} · {part['process']} · {part['material']}  \n"
                        f"Envelope {part['bbox_L_mm']} × {part['bbox_W_mm']} × {part['bbox_H_mm']} mm · "
                        f"tolerance: {part['documented_tolerance'].lower()}")
            if part["open_input"]:
                st.warning(f"Open input: {part['open_input']}.")
        model = st.selectbox("Model", list(live.MODELS), format_func=live.MODELS.get, key="assistant_model",
                             help="The free pool tries capable free models in order and skips busy ones; each answer shows the model that replied.")
        user_key, key = api_key_box("assistant")
    with left:
        frame(PAGES_URL + "viewer.html?part=" + urllib.parse.quote(part["step_name"]), 560)

    thread_id = f"{part['step_name']}|{role}|{lens}"
    threads = st.session_state.setdefault("threads", {})
    history = threads.setdefault(thread_id, [])
    st.markdown(f"#### Ask the micro-machine as **{role.lower()}**")
    st.caption("Answers use only the bill of materials, the case summary and the frozen plan for the selected lens. "
               "Each statement is tagged with its source; anything not documented is flagged with who should provide it.")
    for q, a, meta in history:
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            st.markdown(a)
            st.caption(meta)
    asked = st.session_state.setdefault("questions_on_app_key", 0)
    starter = st.button(f"Suggested: {STARTERS[role]}", key="starter_" + thread_id)
    question = st.chat_input("Ask about this part, its planning or its open inputs")
    if starter:
        question = STARTERS[role]
    if question:
        if not key:
            st.info("Paste an OpenRouter key above to ask questions.")
        elif not user_key and asked >= SESSION_CAP_QUESTIONS:
            st.info("The shared allowance for this session is used up. Paste your own OpenRouter key to continue.")
        else:
            try:
                with st.spinner("Consulting the micro-machine record..."):
                    out = live.ask(key, model, part=part, role=role, lens=lens, question=question,
                                   history=[(q, a) for q, a, _ in history])
                meta = f"Sources: BOM, case summary, {out['plan_source']} · model {out['returned_model']} · {out['latency_s']} s"
                history.append((question, out["answer"], meta))
                if not user_key:
                    st.session_state["questions_on_app_key"] = asked + 1
                st.rerun()
            except live.LiveError as e:
                st.error(str(e))

# ---------------------------------------------------------------- explorer
with explorer:
    st.caption(f"Frozen records of both planning runs, read-only. Also available at {PAGES_URL}")
    frame(PAGES_URL, 1150)

# ---------------------------------------------------------------- live planning
with workbench:
    st.info("Runs the frozen controller v1.0.1 on a hosted free model. Outputs are for exploration and are not part "
            "of the reported results. Free endpoints may log prompts, so do not enter confidential information.")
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
        st.markdown("**Current I5S levels**")
        cols = st.columns(5)
        sc["current_i5s"] = {d: cols[i].number_input(d, 0, 4, int(sc["current_i5s"][d]), key="lvl" + d)
                             for i, d in enumerate(DIMS)}
        sc["documents"] = []
        sc.pop("provenance", None)
    with right:
        typ = st.radio("Typology", list(TYPOLOGIES), format_func=lambda k: f"{k} · {TYPOLOGIES[k]}", horizontal=True)
        wf = st.radio("Workflow", list(WORKFLOWS), format_func=WORKFLOWS.get, horizontal=True)
        model = st.selectbox("Model (recorded)", list(live.MODELS), format_func=live.MODELS.get, index=0,
                             help="A fixed model keeps runs comparable. The free pool is the most available option; in D the first model that answers is kept for all three calls.")
        c1, c2 = st.columns(2)
        seed = c1.number_input("Seed", 0, 10**9, 42001)
        reasoning = c2.checkbox("Enable model reasoning", value=False,
                                help="Off by default, as in the frozen runs. Reasoning tokens count toward the output budget.")
        user_key, key = api_key_box("planning")
        used = st.session_state.setdefault("plans_on_app_key", 0)
        if not user_key:
            st.caption(f"App key: {max(0, SESSION_CAP_PLANS - used)} of {SESSION_CAP_PLANS} plans left in this session.")
        disabled = not key or (not user_key and used >= SESSION_CAP_PLANS) or not sc["stages"]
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
        st.caption(f"Model: {', '.join(models)} · calls: {len(rec['calls'])} · "
                   f"schema modes: {', '.join(c['schema_mode'] for c in rec['calls'])} · controller {rec['controller_code_sha256'][:12]}")
        if rec["failure"]:
            st.error(f"Recorded failure: {rec['failure']}. The final text is the initial draft, as in the frozen protocol.")
        g = rec.get("final_checks", {})
        st.markdown(" · ".join(f"{GUARDS[k]} {'✅' if g.get(k, {}).get('passed') else '❌'}" for k in GUARDS))
        t1, t2, t3 = st.tabs(["Final plan", "Model output by call", "Record (JSON)"])
        t1.text(rec["final_response"])
        with t2:
            for c in rec["calls"]:
                with st.expander(f"{c['label']} · finish {c['finish_reason']} · {c['latency_s']} s"):
                    st.text(c["text"])
        with t3:
            st.download_button("Download record", json.dumps(rec, ensure_ascii=False, indent=1),
                               file_name=f"live_{rec['condition']}_{rec['typology']}.json", mime="application/json")
            st.json({k: v for k, v in rec.items() if k not in ("calls", "final_response")}, expanded=False)
