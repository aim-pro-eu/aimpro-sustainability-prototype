"""The structure of an ALM run, from the events their agents emit (agent_system/events.py, schema alm.event/1).

The events carry no prompt or answer, only what happened: the lead's calls, each specialist step, each retrieval, the
reviews and the final check. They place the model calls recorded by alm_gateway.py in their steps: a step becomes a
Core::ToolCall "delegate: <agent>" that invokes the model calls its agent made during the step, a retrieval a ToolCall
"search_documents" with an estimated energy, a verdict an Annotation. run.finished composes the run's consumption.
"""
from datetime import datetime, timedelta

import alm_gateway as AG
import coremodel as CM

SCHEMA = "alm.event/1"
RETRIEVAL_WATTS = 5.0


def _local(iso):
    return datetime.fromisoformat(iso).astimezone().replace(tzinfo=None)


def _calls(wf, agent=None):
    return [s for s in wf["steps"] if s["_class"] == "Core::ModelCall" and (agent is None or CM.note(s, "agent", "alm") == agent)]


def _within(call, start, end):
    t = datetime.fromisoformat(call["issuedAt"])
    return start - timedelta(seconds=1) <= t <= end


def run_started(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "intent", d.get("intent"))


def plan_decided(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "plan", d.get("status"))


def _taken(wf):
    """The ids of the model calls already invoked by a delegate step."""
    return {i for s in wf["steps"] if s["_class"] == "Core::ToolCall" for i in s.get("invokes", [])}


def lead_call(doc, act, wf, d, t):
    start = t - timedelta(milliseconds=d.get("duration_ms") or 0)
    taken = _taken(wf)
    lead = next((c for c in _calls(wf) if CM.note(c, "role", "alm") == "lead"), None)
    lead_agent = CM.note(lead, "agent", "alm") if lead else None
    for c in _calls(wf):
        if c["id"] in taken or CM.note(c, "contract", "alm") is not None:
            continue
        if lead is not None and CM.note(c, "agent", "alm") != lead_agent:
            continue
        if _within(c, start, t):
            CM.annotate(c, "alm", "contract", d.get("contract"))
            CM.annotate(c, "alm", "role", "lead")


def retrieval(doc, act, wf, d, t):
    dur = (d.get("duration_ms") or 0) / 1000.0
    e = {"wh": RETRIEVAL_WATTS * dur / 3600.0, "confidence": "ESTIMATED", "durationS": dur, "instrument": "MI-ESTIMATE-RETRIEVAL",
         "scope": "retrieval", "baselineSubtracted": False,
         "source": "retrieval of %s document(s) took %.3f s, at an assumed %.0f W" % (d.get("documents"), dur, RETRIEVAL_WATTS)}
    rid = "%s.%d" % (wf["id"], len(wf["steps"]) + 1)
    step = {"_class": "Core::ToolCall", "id": rid, "issuedAt": CM.ms(t - timedelta(seconds=dur)), "toolName": "search_documents",
            "returns": CM.response(rid + "-T", None, CM.metrics_for(doc, rid, e, "retrieval", end=t))}
    CM.annotate(step, "alm", "step", d.get("step_id"))
    CM.annotate(step, "alm", "documents", d.get("documents"))
    wf["steps"].append(step)


def step_finished(doc, act, wf, d, t):
    start = t - timedelta(milliseconds=d.get("duration_ms") or 0)
    taken = _taken(wf)
    calls = [c["id"] for c in _calls(wf, d.get("agent")) if c["id"] not in taken and _within(c, start, t)]
    rid = "%s.%d" % (wf["id"], len(wf["steps"]) + 1)
    step = {"_class": "Core::ToolCall", "id": rid, "issuedAt": CM.ms(start), "toolName": "delegate: %s" % d.get("agent"), "invokes": calls}
    for k, v in (("step", d.get("step_id")), ("role", d.get("role")), ("status", d.get("status")),
                 ("findings", ", ".join(d.get("finding_codes") or []))):
        CM.annotate(step, "alm", k, v)
    wf["steps"].append(step)


def provider_call(doc, act, wf, d, t):
    for c in _calls(wf, d.get("agent")):
        if CM.note(c, "providerTokens", "alm") is None:
            CM.annotate(c, "alm", "providerTokens", "%s/%s" % (d.get("input_tokens"), d.get("output_tokens")))
            return


def review(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "review", "%s: %s%s" % (d.get("stage"), d.get("verdict"), " (step %s)" % d["step_id"] if d.get("step_id") else ""))


def final_checked(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "final", "%s, %s, %s" % (d.get("synthesis"), d.get("verdict"), d.get("response_kind")))
    CM.annotate(wf, "alm", "findings", ", ".join(d.get("finding_codes") or []))


def run_finished(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "response", d.get("response_kind"))
    CM.annotate(wf, "alm", "error", d.get("error_type"))
    if not wf["steps"]:
        act["calls"].remove(wf)
        CM.annotate(act, "alm", "emptyRun", CM.note(wf, "run", "alm"))
        return
    wf["returns"] = {"_class": "Core::Response", "result": str(d.get("response_kind") or ""),
                     "consumption": CM.compose(doc, wf["id"], wf["steps"], wf["rules"], None, AG.DOM)}
    lim = [c["threshold"] for c in AG.limits(act)]
    wctx = {"workflow": {"id": wf["id"], "energyWh": round(AG.workflow_wh(wf), 4), "limitWh": min(lim) if lim else None,
                         "modelCalls": len(_calls(wf)), "toolCalls": sum(s["_class"] == "Core::ToolCall" for s in wf["steps"])},
            "type": CM.type_context(act["type"], AG.DOM), "request": None, "event": None}
    for rule, text in CM.apply_rules(CM.session_obj(doc)["objectives"], act["type"], wctx, AG.DOM):
        CM.observe(doc, act, rule, text, about=wf["id"])


HANDLERS = {"run.started": run_started, "plan.decided": plan_decided, "lead.call": lead_call, "retrieval": retrieval,
            "step.finished": step_finished, "provider.call": provider_call, "review": review,
            "final.checked": final_checked, "run.finished": run_finished}


def receive(ev):
    """Applies one event of their log to the session of its context."""
    if not isinstance(ev, dict) or ev.get("schema") != SCHEMA or not ev.get("run_id") or not ev.get("type") or not ev.get("time"):
        raise ValueError("not an alm.event/1 event")
    data = ev.get("data") if ev.get("data") is not None else {}
    if not isinstance(data, dict):
        raise ValueError("the data of an alm.event/1 event must be an object")
    if not ev.get("context_id"):
        return {"ok": True, "recorded": False}
    meta = {"run": ev["run_id"], "request": ev.get("request_id") or ev["run_id"], "context": ev["context_id"],
            "mode": ev.get("mode"), "label": None}
    handler = HANDLERS.get(ev["type"])
    sid = AG.sid_for(meta["context"])
    with AG.lock_for(sid):
        doc = AG.session_doc(meta["context"])
        act, wf = AG.run_workflow(doc, meta)
        if handler:
            handler(doc, act, wf, data, _local(ev["time"]))
        AG.save(doc)
    return {"ok": True, "recorded": True}
