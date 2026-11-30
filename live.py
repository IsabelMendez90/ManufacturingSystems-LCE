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

MODELS = {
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
        raise LiveError("OpenRouter rate limit reached (free models allow 20 requests per minute and a daily cap). Try later.")
    if r.status_code in (401, 403):
        raise LiveError("The OpenRouter key was rejected.")
    if r.status_code != 200:
        raise LiveError(f"OpenRouter returned HTTP {r.status_code}. No automatic retry.")
    data = r.json()
    if "error" in data or not data.get("choices"):
        raise LiveError("OpenRouter returned an error or no choices.")
    choice = data["choices"][0]
    msg = choice.get("message") or {}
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
    final = call["text"]
    engineering = lifecycle = None
    if call["finish_reason"] != "stop":
        rec["failure"] = {"kind": "incomplete", "call": "draft_0"}
    elif condition == "D":
        native = []
        for i, schema in enumerate(schemas(c), 1):
            entry = chat(api_key, model, messages(c, typology, i, call["text"], engineering), seed=seed, schema=schema,
                         reasoning=reasoning, max_tokens=c["max_tokens"], temperature=c["temperature"], top_p=c["top_p"])
            entry["label"] = f"draft_{i}"; rec["calls"].append(entry)
            if entry["finish_reason"] != "stop":
                rec["failure"] = {"kind": "incomplete", "call": entry["label"]}; break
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
