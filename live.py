"""Live planning through OpenRouter. Outputs are never part of the evidence.

The workflow logic is the frozen controller v1.0.1 (package ``ijpr``): prompts, schemas, local
validation, source expansion, rendering and the five heuristic guards are imported unchanged.
Only the inference endpoint differs from the frozen local runs. Every call is recorded.
"""
import copy
import json
import re
import time
from pathlib import Path

import requests

from ijpr.common import digest, now
from ijpr.prompts import build
from ijpr.technical_controller import schemas, messages, expand_engineering, expand_lifecycle
from ijpr.fd_quality import validate, render, technical_screens
from ijpr.verification import verify

ROOT = Path(__file__).resolve().parent
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
TEMPLATE = json.loads((ROOT / "config" / "live_template.json").read_text(encoding="utf-8"))
CONTROLLER_HASH = digest({p.name: digest(p.read_bytes()) for p in sorted((ROOT / "ijpr").glob("*.py"))})

FREE_POOL = ["google/gemma-4-31b-it:free", "google/gemma-4-26b-a4b-it:free",
             "nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"]
MODELS = {
    "pool": "First available capable free model (Gemma 4, Nemotron 3)",
    "google/gemma-4-31b-it:free": "Gemma 4 31B (free, dense)",
    "google/gemma-4-26b-a4b-it:free": "Gemma 4 26B A4B (free, mixture of experts)",
}


class LiveError(RuntimeError):
    pass


def _strip_fence(text):
    m = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text or "", re.S)
    return (m.group(1), True) if m else (text, False)


def chat(api_key, model, msgs, *, seed, schema=None, reasoning=False, max_tokens=2000, temperature=0.2, top_p=1.0):
    """One recorded call. A schema is first requested as structured output; if the endpoint
    rejects it (HTTP 400), one call is made with the schema stated in the prompt instead.
    Validation is always local. Rate limits are reported, never retried automatically."""
    def post(body):
        t0 = time.perf_counter()
        r = requests.post(ENDPOINT, json=body, timeout=(15, 240),
                          headers={"Authorization": f"Bearer {api_key}", "X-Title": "LCE-I5S live planning"})
        return r, time.perf_counter() - t0

    body = {"model": model, "messages": msgs, "temperature": temperature, "top_p": top_p,
            "max_tokens": max_tokens, "seed": seed, "stream": False}
    if model == "pool":  # OpenRouter tries the listed models in order and falls back when one is unavailable
        body["model"], body["models"] = FREE_POOL[0], FREE_POOL
    if reasoning:
        body["reasoning"] = {"enabled": True}
    mode = "none"
    if schema is not None:
        mode = "json_schema"
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "controller_fields", "strict": True, "schema": schema}}
    r, latency = post(body)
    if r.status_code == 400 and schema is not None:
        mode = "schema_in_prompt"
        body.pop("response_format")
        body["messages"] = msgs[:-1] + [{**msgs[-1], "content": msgs[-1]["content"]
                                         + "\nRESPONSE JSON SCHEMA\n" + json.dumps(schema, separators=(",", ":"))
                                         + "\nReturn only one JSON object that validates against this schema."}]
        r, latency = post(body)
    if r.status_code == 429:
        try:
            detail = (r.json().get("error") or {}).get("message", "")
        except ValueError:
            detail = ""
        detail = re.sub(r"sk-or-[\w-]+", "[key]", str(detail))[:240]
        hint = ("This model is busy at its provider; choose 'Any free model' or try again in a minute."
                if "upstream" in detail.lower() or "provider" in detail.lower() or "temporarily" in detail.lower()
                else "Free models allow 20 requests per minute and a daily allowance per account.")
        raise LiveError(f"OpenRouter rate limit (HTTP 429). {hint}" + (f" Detail: {detail}" if detail else ""))
    if r.status_code in (401, 403):
        raise LiveError("The OpenRouter key was rejected.")
    if r.status_code != 200:
        raise LiveError(f"OpenRouter returned HTTP {r.status_code}. No automatic retry.")
    data = r.json()
    if "error" in data or not data.get("choices"):
        raise LiveError("OpenRouter returned an error or no choices.")
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    if not (msg.get("content") or "").strip():
        raise LiveError(f"The model {data.get('model')} returned no text (finish reason: {choice.get('finish_reason')}). "
                        "Try again; the free pool will usually route to another model.")
    return {"requested_at": now(), "request_messages": body["messages"], "schema_mode": mode,
            "text": msg.get("content") or "", "finish_reason": choice.get("finish_reason"),
            "reasoning_returned": bool(msg.get("reasoning") or msg.get("reasoning_details")),
            "returned_model": data.get("model"), "returned_provider": data.get("provider"),
            "usage": data.get("usage"), "latency_s": round(latency, 1)}


def config_for(scenario, model, plan_subject):
    c = copy.deepcopy(TEMPLATE)
    c["scenario"] = scenario
    c["model"] = model
    c["plan_subject"] = plan_subject
    return c


def run(api_key, model, scenario, typology, condition="D", *, plan_subject, seed=42001, reasoning=False):
    """Run one plan with workflow A, B, C or D. Returns a record shaped like the frozen runs."""
    c = config_for(scenario, model, plan_subject)
    rec = {"mode": "live_not_evidence", "condition": condition, "typology": typology, "model_requested": model,
           "seed": seed, "reasoning_requested": reasoning, "controller_code_sha256": CONTROLLER_HASH,
           "config_sha256": digest(c), "scenario": scenario, "plan_subject": plan_subject,
           "started_at": now(), "calls": [], "status": "running", "failure": None, "transformations": []}
    first = build(c, condition, typology)
    call = chat(api_key, model, first, seed=seed, reasoning=reasoning,
                max_tokens=c["max_tokens"], temperature=c["temperature"], top_p=c["top_p"])
    call["label"] = "draft_0"; rec["calls"].append(call)
    if model == "pool" and call.get("returned_model"):
        model = call["returned_model"]  # keep one model across the three D calls
        rec["model_pinned_after_draft_0"] = model
    final = call["text"]
    engineering = lifecycle = None
    if call["finish_reason"] != "stop":
        rec["failure"] = {"kind": "incomplete", "call": "draft_0", "finish_reason": call["finish_reason"],
                          "model": call["returned_model"]}
    elif condition == "D":
        native = []
        for i, schema in enumerate(schemas(c), 1):
            entry = chat(api_key, model, messages(c, typology, i, call["text"], engineering), seed=seed, schema=schema,
                         reasoning=reasoning, max_tokens=c["max_tokens"], temperature=c["temperature"], top_p=c["top_p"])
            entry["label"] = f"draft_{i}"; rec["calls"].append(entry)
            if entry["finish_reason"] != "stop":
                rec["failure"] = {"kind": "incomplete", "call": entry["label"], "finish_reason": entry["finish_reason"],
                                  "model": entry["returned_model"]}; break
            text, fenced = _strip_fence(entry["text"])
            if fenced:
                rec["transformations"].append({"call": entry["label"], "operation": "removed markdown code fence before JSON parsing"})
            try:
                data = json.loads(text); validate(data, schema)
            except (ValueError, TypeError) as exc:
                rec["failure"] = {"kind": "invalid_output", "call": entry["label"], "reason": str(exc)[:300]}; break
            native.append(data)
            if i == 1:
                engineering = expand_engineering(typology, data)
            else:
                lifecycle = expand_lifecycle(typology, data)
                final = render(c, engineering, lifecycle, typology)
                rec["transformations"].append({"operation": "expand_native_source_identifiers_and_render",
                                               "manual_plan_edit": False})
        rec["native_selections"] = native
    rec["final_response"] = final
    rec["final_checks"] = verify(final, typology, scenario) if final else {}
    if engineering and lifecycle:
        rec["technical_screens"] = technical_screens(engineering, lifecycle)
    rec["status"] = "complete" if not rec["failure"] else rec["failure"]["kind"]
    rec["ended_at"] = now()
    return rec


PRESETS = {
    "Micro-machine (case v1.0.1)": {"scenario": TEMPLATE["scenario"], "plan_subject": TEMPLATE["plan_subject"]},
    "Precision-component manufacturer (v1.0, Appendix B)": {
        "scenario": {"objective": "Design a manufacturing-system improvement plan for a small manufacturer of precision components, considering LCE stages and Industry 5.0 I5S principles.",
                     "industry": "precision component manufacturing", "company_type": "small manufacturer",
                     "role": "manufacturing systems engineer", "stages": TEMPLATE["scenario"]["stages"],
                     "current_i5s": {d: 1 for d in ["Social", "Sustainable", "Sensing", "Smart", "Safe"]}, "documents": []},
        "plan_subject": "precision component manufacturing"},
}


# ---------------------------------------------------------------------------
# Role-adaptive micro-machine assistant (human digital twin demonstrator).
# Grounded only on the author-confirmed BOM, the case summary and the frozen
# run-2 D plans. Never evidence; answers carry source tags.
# ---------------------------------------------------------------------------
DOCS = ROOT / "docs" / "data"

ROLES = {
    "Manufacturing systems engineer": {
        "focus": "process routing, capacity, layout, fixtures, assembly sequence and ramp-up of small engineer-to-order batches",
        "may_decide": "propose process and layout alternatives and the evidence needed to compare them",
        "may_not_decide": "release products, approve supplier contracts or sign off safety"},
    "Quality engineer": {
        "focus": "critical-to-quality characteristics, tolerances, measurement systems, inspection and qualification evidence",
        "may_decide": "define verification methods, acceptance criteria to be agreed and inspection plans",
        "may_not_decide": "approve commercial terms with suppliers or production volumes"},
    "Supply-chain analyst": {
        "focus": "make-or-buy, supplier selection and qualification, lead times, catalog modules and continuity of supply",
        "may_decide": "shortlist suppliers and request quotations and qualification records",
        "may_not_decide": "change technical specifications or accept quality deviations"},
    "Safety and compliance engineer": {
        "focus": "machine safety, food-contact materials, operator exposure, OT security and applicable standards",
        "may_decide": "block release until hazards and compliance evidence are documented",
        "may_not_decide": "approve production or certify compliance without documented evidence"},
    "Plant manager": {
        "focus": "trade-offs between cost, time, risk and capability, stage gates, resources and accountability",
        "may_decide": "approve gates once the responsible roles provide the evidence",
        "may_not_decide": "bypass evidence required by quality or safety"},
}
LENS = {"Product Transfer": "PT", "Technology Transfer": "TT", "Facility Design": "FD"}


def _load(name):
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def bom_rows():
    return _load("micromachine_bom.json")["rows"]


def plan_excerpt(typology, repetition=1):
    run_id = f"D_{typology}_{repetition:02d}"
    rec = next(r for r in _load("runs_mm.json") if r["run_id"] == run_id)
    return run_id, rec["final_response"]


def ask(api_key, model, *, part, role, lens, question, history=(), seed=7, max_tokens=2500):
    """One grounded answer. `part` is a BOM row (English presentation copy)."""
    rows = bom_rows()
    bom_txt = "\n".join(f"- {r['name']} | qty {r['qty']} | {r['make_buy']} | {r['process']} | {r['material']}"
                        + (f" | OPEN: {r['open_input']}" if r["open_input"] else "") for r in rows)
    part_txt = json.dumps({k: part[k] for k in ["name", "module", "qty", "material", "make_buy", "process",
                                                 "typology_role", "documented_tolerance", "open_input",
                                                 "bbox_L_mm", "bbox_W_mm", "bbox_H_mm"]}, ensure_ascii=False)
    run_id, plan = plan_excerpt(LENS[lens])
    r = ROLES[role]
    system = (
        "You are the role-adaptive decision-support twin of a modular desktop CNC micro-machine, used for early "
        "manufacturing-system planning with Life Cycle Engineering and Industry 5.0 I5S principles. "
        f"The user acts as: {role}. Emphasize {r['focus']}. This role may {r['may_decide']}, but may not {r['may_not_decide']}.\n"
        "Rules. Use only the SOURCES below. Tag every factual statement with its source: [BOM], [PART], [CASE] or "
        f"[PLAN {run_id}]. If something is not in the sources, write [NOT DOCUMENTED], say which role or supplier "
        "should provide it, and do not guess. Never invent dimensions, tolerances, prices, lead times, standards "
        "compliance or test results. Recommendations are proposals for human review. Answer in the language of the "
        "question, in at most 250 words, then two short closing lines: 'Decision boundary:' for this role and "
        "'Evidence to request next:'.")
    sources = (f"CASE\n{TEMPLATE['scenario']['case_data']}\n\nPART\n{part_txt}\n\nBOM\n{bom_txt}\n\n"
               f"PLAN {run_id} (frozen run 2, workflow D, {lens})\n{plan}")
    msgs = [{"role": "system", "content": system + "\n\nSOURCES\n" + sources}]
    for q, a in list(history)[-3:]:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": question})
    call = chat(api_key, model, msgs, seed=seed, max_tokens=max_tokens, temperature=0.2, top_p=1.0)
    return {"answer": call["text"], "plan_source": run_id, "returned_model": call["returned_model"],
            "finish_reason": call["finish_reason"], "latency_s": call["latency_s"], "usage": call["usage"],
            "controller_code_sha256": CONTROLLER_HASH, "asked_at": call["requested_at"]}
