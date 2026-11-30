"""Build the static data bundle for the web evidence explorer.

Reads the frozen definitive run directory without modifying it and writes compact JSON
files for docs/data. Every exported record keeps its run_id, protocol_id and the SHA-256 of
the source file so a reviewer can trace each displayed item back to the frozen record.

Usage
    python scripts/build_web_data.py <bom_csv> <traceability_csv> <out_dir> name=<case_dir> [name=<case_dir> ...]

Each case directory must contain runs/, FREEZE.json, RUN_COMPLETED.json, protocol.json and the
descriptive tables content_stability_pairs.csv, D_native_choices.csv and D_proposed_targets.csv.
"""
import csv, hashlib, json, re, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

bom_csv, trace_csv, out = (Path(a) for a in sys.argv[1:4])
datasets = [a.split("=", 1) for a in sys.argv[4:]]
out.mkdir(parents=True, exist_ok=True)

# Case-data uptake: plans that mention case-specific content. For D the rendered plan heading is
# controller text and is removed before matching.
UPTAKE = {"extruder": r"extrud", "food": r"food", "stainless steel": r"stainless",
          "linear slides": r"velmex|xn10|linear slide", "micro-machine": r"micro-?machine",
          "precision component": r"precision[- ]component"}
HEADING = re.compile(r"^Proposed .* plan for .*\. All plant-specific inputs remain unverified\.$", re.M)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

summary = {}
for name, srcdir in datasets:
    src = Path(srcdir)
    choices, targets = defaultdict(list), defaultdict(list)
    for r in rows(src / "D_native_choices.csv"):
        choices[r["run_id"]].append({k: r[k] for k in ("package", "choice_id", "native_reason")})
    for r in rows(src / "D_proposed_targets.csv"):
        targets[r["run_id"]].append({k: r[k] for k in ("dimension", "stipulated_current", "proposed_target", "native_reason", "achieved_maturity_verified")})
    
    runs = []
    for p in sorted((src / "runs").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        checks = {k: {"passed": v.get("passed"), "findings": v.get("findings", []),
                      "violations": v.get("violations", []), "method": v.get("method")}
                  for k, v in (d.get("final_checks") or {}).items()}
        calls = [{"label": c.get("label"), "finish_reason": c.get("finish_reason"),
                  "model": c.get("returned_model"), "latency_s": round(c.get("latency_seconds") or 0, 1),
                  "usage": c.get("usage")} for c in d.get("calls", [])]
        ts = d.get("technical_screens") or {}
        runs.append({
            "run_id": d["run_id"], "condition": d["condition"], "typology": d["typology"],
            "repetition": d["repetition"], "status": d["status"],
            "final_response": d.get("final_response") or "",
            "native_initial": d.get("original_response") or "",
            "native_structured": d.get("last_generated_response") if d["condition"] == "D" else "",
            "checks": checks, "technical_screens": ts.get("checks", {}),
            "transformations": d.get("transformations", []),
            "native_choices": choices.get(d["run_id"], []),
            "proposed_targets": targets.get(d["run_id"], []),
            "calls": calls, "input_tokens": d.get("input_tokens"), "output_tokens": d.get("output_tokens"),
            "latency_s": round(d.get("latency_seconds") or 0, 1),
            "generation_failure": d.get("generation_failure"),
            "source_file": f"runs/{p.name}", "source_sha256": sha(p),
        })
    
    stab = defaultdict(lambda: defaultdict(list))
    for r in rows(src / "content_stability_pairs.csv"):
        if r["phase"] != "final":
            continue
        key = f'{r["condition"]}|{r["typology"]}'
        for m in ("topics_jaccard", "recommendations_jaccard", "deliverables_jaccard"):
            if r[m] not in ("", None):
                stab[key][m].append(float(r[m]))
    stability = {k: {m: round(mean(v), 3) for m, v in ms.items()} for k, ms in stab.items()}
    
    freeze = json.loads((src / "FREEZE.json").read_text(encoding="utf-8"))
    done = json.loads((src / "RUN_COMPLETED.json").read_text(encoding="utf-8"))
    meta = {
        "experiment": "Definitive generation experiment v1.0",
        "protocol_id": freeze.get("protocol_id"), "freeze_id": done.get("freeze_id"),
        "frozen_at": freeze.get("frozen_at"), "completed_at": done.get("completed_at"),
        "model": "Mistral 7B Instruct v0.3, Q4_K_M (Ollama, local)",
        "attempted": done.get("attempted_plans"), "native_calls": done.get("native_calls"),
        "scenario": "Stipulated small precision-component manufacturer; no plant documents; I5S levels stipulated at 1",
        "boundary": "Generation and procedural observations only. Guards are lexical heuristics, not engineering validation. Independent expert ratings pending.",
    }
    cfg = json.loads((src / "protocol.json").read_text(encoding="utf-8"))["configuration"]
    sc = cfg["scenario"]
    meta.update({"protocol_version": cfg.get("protocol_version"), "objective": sc.get("objective"),
                 "case_data": sc.get("case_data", ""), "prompt_character_limit": cfg.get("prompt_character_limit")})
    if name != "v1":
        meta["experiment"] = "Micro-machine out-of-sample case (controller v1.0.1)"
        meta["scenario"] = "Engineer-to-order production of the modular desktop CNC micro-machine; author-confirmed BOM summary; I5S levels stipulated at 1"
    uptake = {}
    for cond in "ABCD":
        rs = [r for r in runs if r["condition"] == cond]
        texts = [HEADING.sub("", r["final_response"]) for r in rs]
        uptake[cond] = {k: sum(bool(re.search(p, t, re.I)) for t in texts) for k, p in UPTAKE.items()}
    tgt = defaultdict(int)
    for lst in targets.values():
        for t in lst: tgt[t["proposed_target"]] += 1
    summary[name] = {"meta": meta, "stability": stability, "uptake": uptake, "d_targets": dict(tgt)}
    (out / f"runs_{name}.json").write_text(json.dumps(runs, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

bom = rows(bom_csv)
trace = rows(trace_csv)
(out / "summary.json").write_text(json.dumps({"datasets": summary, "order": [n for n, _ in datasets]}, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "micromachine_bom.json").write_text(json.dumps({"status": "author_confirmed" if bom and bom[0].get("verified_by") else "unverified_prefill", "open_items": sum(1 for b in bom if b.get("notes","").startswith("ABIERTO")), "rows": bom}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
(out / "feedback_traceability.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
manifest = {f.name: sha(f) for f in sorted(out.glob("*.json")) if f.name != "manifest.json"}
(out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
print(len(datasets), "datasets;", {f: round((out / f).stat().st_size / 1e3) for f in manifest}, "kB")
