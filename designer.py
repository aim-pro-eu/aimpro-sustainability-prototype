"""A tutor designs a learning scenario with an agentic workflow (AIM-PRO domain, same metamodel).

The tutor writes a brief and an energy budget per learner. The workflow, recorded as one Core::Workflow, then
  1. searches the activity catalogue (a ToolCall that `invokes` a ModelCall to the embedding model),
  2. plans the scenario with a large model, choosing only among the activities found,
  3. estimates the plan's footprint and validates it (two ToolCalls, the functions the scenario sheet uses),
  4. revises the plan with the large model while the estimate is over the budget (at most MAX_REVISIONS times),
  5. drafts one task per activity with a small model (a nested Workflow in mode PARALLEL).
The result is a proposal. Nothing is saved as a scenario until the tutor does it on the scenario sheet; the decision is
an ActivityEvent of the session. The metamodel has no loop: the record lists the steps that ran.
"""
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import coremodel as CM
import external_meter as XM

ctx = None   # the server module, set by server.py
DIR = os.path.join(CM.ROOT, "data", "designs")
os.makedirs(DIR, exist_ok=True)
TOOL_WATTS = 5.0      # assumed power of one busy core while a tool of the server runs
MAX_REVISIONS = 2
CANDIDATES = 10
FIELDS = ("name", "activities", "greenCompetencies", "tutorStyle")   # what the plan decides, compared with what is saved
_lock = threading.Lock()


def path(sid):
    return os.path.join(DIR, re.sub(r"[^\w-]", "", sid) + ".json")


def save(doc):
    XM.save_doc(path(CM.session_obj(doc)["id"]), doc, "aimpro")


def validate(doc):
    return CM.validate(doc, {})


def get(sid):
    doc = ctx.load(path(sid))
    return {"doc": doc, "conformance": validate(doc)}


def listing():
    return sorted(f[:-5] for f in os.listdir(DIR) if f.endswith(".json"))


class Run:
    """The steps of one design workflow; the record is saved when the workflow ends, also when it fails."""

    def __init__(self, doc, act, wf, emit):
        self.doc, self.act, self.wf, self.emit = doc, act, wf, emit

    def next_id(self):
        return "%s.%d" % (self.wf["id"], len(self.wf["steps"]) + 1)

    def added(self, step):
        self.emit({"type": "step", "id": step["id"], "what": step.get("purpose") or step.get("toolName") or step.get("mode")})

    def tool(self, name, given, fn):
        """Runs a tool of the server. Its energy is estimated from the CPU time of its own thread; a model call it makes
        is a step of its own, so it is not in this figure."""
        rid = self.next_id()
        step = {"_class": "Core::ToolCall", "id": rid, "issuedAt": CM.ms(), "input": given[:2000], "toolName": name}
        self.wf["steps"].append(step)
        t0, c0 = time.time(), time.thread_time()
        value, shown = fn(step)
        cpu, dur = time.thread_time() - c0, time.time() - t0
        e = {"wh": TOOL_WATTS * cpu / 3600.0, "confidence": "ESTIMATED", "durationS": dur, "instrument": "MI-ESTIMATE-CPU",
             "scope": "server process", "source": "tool used %.1f ms of CPU, at an assumed %.0f W per busy core" % (cpu * 1000, TOOL_WATTS)}
        step["returns"] = CM.response(rid + "-T", shown[:4000], CM.metrics_for(self.doc, rid, e, "tool " + name))
        self.added(step)
        return value

    def model(self, purpose, prof, system, user, schema, max_tokens):
        """One measured call to a local chat model, whose answer must follow a JSON schema."""
        rid = self.next_id()
        issued = CM.ms()
        with ctx.GEN_LOCK:
            m = ctx.METER.start()
            try:
                r = chat(prof, system, user, schema, max_tokens)
            finally:
                e = ctx.METER.stop(m)
                end = datetime.now()
        step = {"_class": "Core::ModelCall", "id": rid, "issuedAt": issued, "input": user[:2000], "purpose": purpose,
                "model": CM.ensure_profile(self.doc, prof), "promptTokens": r.get("prompt_eval_count", 0), "outputTokens": r.get("eval_count", 0),
                "returns": CM.response(rid + "-T", r["message"]["content"], CM.metrics_for(self.doc, rid, e, purpose, end=end))}
        self.wf["steps"].append(step)
        self.added(step)
        return json.loads(r["message"]["content"])


def chat(prof, system, user, schema, max_tokens):
    payload = {"model": prof["name"], "stream": False, "options": {"num_predict": max_tokens, "temperature": 0.2},
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if schema:
        payload["format"] = schema
    if prof.get("thinking"):
        payload["think"] = False
    return ctx.ollama("/api/chat", payload, timeout=600)


# ------------------------------------------------------------------ the steps

def search(run, brief):
    """Activities of the catalogue closest to the brief. The tool invokes the embedding model."""
    def fn(tool):
        rid = run.next_id()
        issued = CM.ms()
        with ctx.GEN_LOCK:
            m = ctx.METER.start()
            try:
                r = ctx.ollama("/api/embed", {"model": ctx.EMBED_MODEL, "input": ["search_query: " + brief]}, timeout=60)
            finally:
                e = ctx.METER.stop(m)
                end = datetime.now()
        emb = CM.ensure_profile(run.doc, {"name": ctx.EMBED_MODEL, "sizeClass": "embedding", "inferenceMode": "SINGLE"})
        call = {"_class": "Core::ModelCall", "id": rid, "issuedAt": issued, "input": brief[:2000], "purpose": "embed the brief", "model": emb,
                "promptTokens": r.get("prompt_eval_count", 0),
                "returns": CM.response(rid + "-T", "a vector of %d numbers" % len(r["embeddings"][0]), CM.metrics_for(run.doc, rid, e, "embed the brief", end=end))}
        run.wf["steps"].append(call)
        tool["invokes"] = [rid]
        ranked = sorted(((ctx.cosine(r["embeddings"][0], v), a) for a, v in ctx.AGENT.vectors.items()), reverse=True)[:CANDIDATES]
        return [a for _s, a in ranked], json.dumps([{"id": a, "similarity": round(s, 3)} for s, a in ranked])
    return run.tool("searchCatalogue", brief, fn)


def catalogue_lines(ids):
    return "\n".join("- %s: %s. %s Small model enough: %s." % (
        a["id"], a["name"], a["description"], "yes" if a["sufficientModelClass"] == "small" else "no") for a in (ctx.ACTIVITIES[i] for i in ids))


def plan_schema(ids):
    return {"type": "object", "required": ["name", "activities", "greenCompetencies", "tutorStyle", "rationale"], "properties": {
        "name": {"type": "string"},
        "activities": {"type": "array", "minItems": 2, "maxItems": 5, "items": {"type": "string", "enum": ids}},
        "greenCompetencies": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": list(ctx.COMPETENCIES)}},
        "tutorStyle": {"type": "string", "enum": ["socratic", "direct"]},
        "rationale": {"type": "string"}}}


PLAN_SYSTEM = ("You help a computer science teacher design a learning scenario in which students may use an AI model. Choose only among the "
               "activities and competencies listed. Choose the activities that fit the teacher's brief, no more than its duration allows, "
               "and the few competencies, of any category, that these activities work on. "
               "Give the scenario a short name and explain your choice in at most two sentences.")


def to_scenario(req, plan):
    keep = lambda xs, known: list(dict.fromkeys(x for x in xs if x in known))
    chosen = keep(plan["activities"], ctx.ACTIVITIES)
    return {"name": plan["name"].strip(), "audience": req["audience"], "durationMin": req["durationMin"], "region": req["region"],
            "tutorStyle": plan["tutorStyle"], "activities": [a for a in ctx.ACTIVITIES if a in chosen],
            "greenCompetencies": [c for c in ctx.COMPETENCIES if c in plan["greenCompetencies"]],
            "constraints": [{"id": "c1", "metricType": "ENERGY", "operator": "LE", "threshold": req["budgetWh"], "unit": "Wh", "scope": "SCENARIO",
                             "targetActivity": None, "role": "LEARNER", "aggregation": "SUM", "violationPolicy": "WARN"}]}


def check(run, sc):
    """Estimate and validation of a plan, by the functions of the scenario sheet."""
    def est(_step):
        r = ctx.estimate(sc)
        short = {"allLargeWh": r["totalWh"], "smallWhereEnoughWh": r["soberWh"], "budgetWh": sc["constraints"][0]["threshold"],
                 "holds": r["outlook"][0]["holds"], "perActivityWh": {x["id"]: x["wh"] for x in r["rows"]}}
        return short, json.dumps(short)

    def val(_step):
        errs = ctx.validate_scenario(sc)
        return errs, json.dumps(errs)
    given = json.dumps({"activities": sc["activities"]})
    return run.tool("estimateFootprint", given, est), run.tool("validateScenario", given, val)


def draft(run, sc, small):
    """One task per activity, as a nested PARALLEL workflow. The calls are sent together; the model runtime decides how
    many it runs at once. The chip counters cannot tell overlapping calls apart, so the whole window is measured once
    and shared between the calls by the time the runtime reports working on each."""
    wid = run.next_id()
    wf = {"_class": "Core::Workflow", "id": wid, "issuedAt": CM.ms(), "input": "one task per activity", "mode": "PARALLEL", "steps": [],
          "rules": run.wf["rules"]}
    system = ("You write tasks for students. Write one concrete task for the activity given, in at most 60 words, addressed to the student. "
              "Say what the student must produce. Do not give the solution. Use invented examples only, never real personal data. "
              "Reply with the task only, as plain text without a title.")

    def one(aid):
        a = ctx.ACTIVITIES[aid]
        user = "Scenario: %s\nAudience: %s\nActivity: %s. %s" % (sc["name"], sc["audience"], a["name"], a["description"])
        issued, t0 = CM.ms(), time.time()
        r = chat(small, system, user, None, 200)   # plain text: a small model often breaks a JSON format
        return {"aid": aid, "user": user, "issued": issued, "wall": time.time() - t0, "end": datetime.now(), "r": r, "load": r.get("load_duration", 0) / 1e9,
                "work": (r.get("prompt_eval_duration", 0) + r.get("eval_duration", 0)) / 1e9}
    with ctx.GEN_LOCK:
        m = ctx.METER.start()
        try:
            with ThreadPoolExecutor(max_workers=len(sc["activities"])) as pool:
                done = list(pool.map(one, sc["activities"]))
        finally:
            e = ctx.METER.stop(m)
    total = sum(d["work"] for d in done) or 1.0
    measured = e["confidence"] == "MEASURED"
    tasks = {}
    for k, d in enumerate(done, 1):
        rid, share = "%s.%d" % (wid, k), d["work"] / total
        part = dict(e, wh=e["wh"] * share, durationS=d["wall"], confidence="HYBRID" if measured else "ESTIMATED",
                    instrument="MI-IOREPORT" if measured else "MI-ESTIMATE-MODEL",
                    allocationRule="%sshare of the parallel window by the time the runtime worked on each call" % (
                        (e["allocationRule"] + "; then ") if e.get("allocationRule") else ""),
                    source="%.1f%% of the %.3f mWh of the parallel window (%s)" % (100 * share, e["wh"] * 1000, e["source"]))
        wf["steps"].append({
            "_class": "Core::ModelCall", "id": rid, "issuedAt": d["issued"], "input": d["user"], "purpose": "draft task: " + d["aid"],
            "model": CM.ensure_profile(run.doc, small), "promptTokens": d["r"].get("prompt_eval_count", 0), "outputTokens": d["r"].get("eval_count", 0),
            "returns": CM.response(rid + "-T", d["r"]["message"]["content"], CM.metrics_for(run.doc, rid, part, "draft task", end=d["end"]))})
        tasks[d["aid"]] = d["r"]["message"]["content"].strip()
    # Whether the runtime really overlapped the calls: clearly above 1 it did, about 1 or less it ran them one after the
    # other. The time spent loading the model is left out of the window.
    window = max(d["wall"] for d in done) - max(d["load"] for d in done)
    CM.annotate(wf, "ollama", "workOverWindow", "%.2f" % (total / max(window, 0.001)))
    wf["returns"] = {"_class": "Core::Response", "result": json.dumps(tasks, ensure_ascii=False)[:4000],
                     "consumption": CM.compose(run.doc, wid, wf["steps"], wf["rules"], None)}
    run.wf["steps"].append(wf)
    run.added(wf)
    return tasks


# ------------------------------------------------------------------ the workflow

def request_of(body):
    brief = (body.get("brief") or "").strip()
    if len(brief) < 15:
        raise ValueError("Describe the scenario in a sentence or two.")
    if body.get("region") not in ctx.ZONES:
        raise ValueError("Unknown grid zone %s." % body.get("region"))
    try:
        budget, minutes = float(body.get("budgetWh")), int(body.get("durationMin") or 90)
    except (TypeError, ValueError):
        raise ValueError("The budget and the duration must be numbers.")
    if not 0 < budget < float("inf") or minutes <= 0:
        raise ValueError("The budget and the duration must be above zero.")
    return {"brief": brief[:1500], "audience": (body.get("audience") or "").strip(), "region": body["region"], "budgetWh": budget, "durationMin": minutes}


def design(body, emit):
    req = request_of(body)
    if not _lock.acquire(blocking=False):
        raise ValueError("Another scenario is being designed; try again when it is done.")
    try:
        return _design(req, (body.get("tutor") or "").strip() or "tutor", emit)
    finally:
        _lock.release()


def _design(req, tutor, emit):
    if not ctx.AGENT.ok:
        raise ValueError("The catalogue search needs the embedding model %s." % ctx.EMBED_MODEL)
    profs = [p for p in ctx.model_profiles() if p["installed"]]
    large = next((p for p in profs if p["sizeClass"] == "large"), None)
    small = next((p for p in profs if p["sizeClass"] == "small"), None)
    if not large or not small:
        raise ValueError("The workflow needs a large and a small model installed in Ollama.")
    device = ctx.device_context(req["region"])
    device["instruments"].append("MI-ESTIMATE-CPU")
    doc = CM.new_doc("ds" + uuid.uuid4().hex[:8], tutor, "", device, req["region"], [], ctx.now(), "aimpro")
    act = CM.new_activity(doc, "scenario_design", [], CM.ms(), [("aimpro", "consumer", "EDUCATOR"), ("aimpro", "budgetWh", req["budgetWh"])])
    wf = {"_class": "Core::Workflow", "id": "d1", "issuedAt": CM.ms(), "input": req["brief"], "mode": "SEQUENTIAL", "steps": [],
          "rules": [r["id"] for r in CM.of_class("CompositionRule")]}
    act["calls"].append(wf)
    run = Run(doc, act, wf, emit)
    sid = CM.session_obj(doc)["id"]
    emit({"type": "start", "session": sid})
    sc = None
    try:
        ids = search(run, req["brief"])
        head = "Brief: %s\nAudience: %s\nDuration: %d minutes\n\nActivities:\n%s\n\nCompetencies (AIM-PRO catalogue):\n%s" % (
            req["brief"], req["audience"] or "not given", req["durationMin"], catalogue_lines(ids),
            "\n".join("- %s: %s (%s)" % (c["id"], c["name"], c.get("category", "Green").replace("_", " "))
                      for c in ctx.COMPETENCIES.values()))
        plan = run.model("plan", large, PLAN_SYSTEM, head, plan_schema(ids), 500)
        sc = to_scenario(req, plan)
        est, errs = check(run, sc)
        revisions = 0
        while (errs or not est["holds"]) and revisions < MAX_REVISIONS:
            revisions += 1
            problem = ("The plan is expected to use %.2f Wh per learner; the limit is %.2f Wh. Expected per activity: %s. Remove or replace "
                       "activities so that the sum is within the limit, and keep the ones that matter most for the brief." % (
                           est["allLargeWh"], req["budgetWh"], ", ".join("%s %.2f Wh" % x for x in est["perActivityWh"].items()))
                       if not est["holds"] else "The plan is not valid: " + " ".join(errs))
            plan = run.model("revise", large, PLAN_SYSTEM, head + "\n\nYour plan: " + json.dumps(plan) + "\n\n" + problem, plan_schema(ids), 500)
            sc = to_scenario(req, plan)
            est, errs = check(run, sc)
        if not errs:
            sc["tasks"] = draft(run, sc, small)
        sc["designSession"] = sid
        out = {"scenario": sc, "rationale": plan["rationale"], "estimate": est, "errors": errs, "revisions": revisions}
        result = json.dumps(out, ensure_ascii=False)
    except Exception as ex:
        result = "stopped: %s" % ex
        # a tool that failed has no consumption; the steps that did run stay recorded
        raise
    finally:
        parts = [s for s in wf["steps"] if s.get("returns")]
        if parts:
            wf["returns"] = {"_class": "Core::Response", "result": result, "consumption": CM.compose(doc, "d1", parts, wf["rules"], None)}
            save(doc)
    emit(dict(out, type="done", session=sid, record=get(sid)))
    return out


def decided(sc):
    """The tutor saved a scenario that came from a proposal: the session records the decision and the scenario."""
    sid = sc.get("designSession")
    if not sid or not os.path.exists(path(sid)):
        return
    doc = ctx.load(path(sid))
    s = CM.session_obj(doc)
    if s.get("context"):
        return          # a later edit of a scenario already approved
    act = s["activities"][0]
    proposal = json.loads(act["calls"][0]["returns"]["result"])["scenario"]
    changed = [k for k in FIELDS + ("audience", "region", "constraints", "tasks") if proposal.get(k) != sc.get(k)]
    s["context"] = sc["id"]
    CM.add_event(doc, act, "proposal-changed-and-approved" if changed else "proposal-approved", about="d1")
    if changed:
        CM.annotate(act, "aimpro", "changedByTutor", ", ".join(changed))
    save(doc)
