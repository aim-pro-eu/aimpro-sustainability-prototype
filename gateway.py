"""Gateway for the second domain: a coding agent in VS Code.

Every call of the agent passes through here and is recorded as an instance of the generic core metamodel:
a Core::Session (actor: the developer, context: the workspace) contains Core::Activity objects (one per command the
developer runs, annotated with the command, the file and the language); each activity contains a Core::Workflow whose steps are Core::ModelCall (forwarded to the local models and measured) and
Core::ToolCall (run by the extension, energy estimated from its duration). Each call returns its result and its
consumption; the workflow's consumption is composed by the shared CompositionRules, and the coding model's
ObservationRules are evaluated on the calls and on the whole workflow.
"""
import json
import os
import re
import urllib.request
import uuid

import coremodel as CM
import external_meter as XM

ctx = None   # the server module, set by server.py
DOM = CM.Domain("coding_model.json")
DIR = os.path.join(CM.ROOT, "data", "coding")
os.makedirs(DIR, exist_ok=True)
TOOL_WATTS = 5.0   # assumed power of the editor process while a tool runs; tool energy is an estimate


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def is_local(url):
    """True when an address is this machine (the gateway never forwards anything elsewhere)."""
    from urllib.parse import urlparse
    return (urlparse(url if "://" in url else "http://" + url).hostname or "") in LOOPBACK


def local_models():
    """Models Ollama serves from this machine. Ollama can also list cloud models, which run remotely; they are left out."""
    tags = ctx.ollama("/api/tags", timeout=5)["models"]
    ok = {m["name"]: m for m in tags if not any(k.startswith("remote") for k in m) and "cloud" not in m["name"].lower()}
    return ok, sorted(m["name"] for m in tags if m["name"] not in ok)


def status():
    local = is_local(ctx.OLLAMA)
    try:
        models, refused = local_models() if local else ({}, [])
        reachable = True
    except Exception:
        models, refused, reachable = {}, [], False
    return {"offline": local and reachable, "modelRuntime": ctx.OLLAMA, "runtimeIsLocal": local, "runtimeReachable": reachable,
            "models": sorted(models), "refusedRemoteModels": refused, "grids": grids(), "secondSource": XM.status(),
            "measurement": "chip energy counters" if ctx.METER.available else "estimated from duration"}


def _require_local(model):
    if not is_local(ctx.OLLAMA):
        raise KeyError("The model runtime %s is not on this machine; the gateway only forwards to a local one." % ctx.OLLAMA)
    models, _ = local_models()
    if model not in models:
        raise KeyError("%s is not a model running on this machine. Local models: %s." % (model, ", ".join(sorted(models)) or "none"))


def _path(sid):
    return os.path.join(DIR, sid + ".json")


def load(sid):
    return ctx.load(_path(sid))


def save(doc):
    XM.save_doc(_path(CM.session_obj(doc)["id"]), doc, "coding")


def validate(doc):
    idx = CM.K.index_of(DOM.objects + doc["objects"])
    return [e for o in doc["objects"] for e in CM.K.check(o, None, idx)]


def grid(doc, consumption=None):
    """The grid of a session as the editor shows it: its zone and the hourly intensity (Electricity Maps) the given
    consumption's CO2 used, or the zone's intensity now when there is none."""
    zone = CM.session_obj(doc)["zone"]
    z = ctx.ZONES.get(zone, {"name": zone})
    co2 = next((m for m in (consumption or {}).get("metrics", []) if m["_class"] == "Core::CO2EmissionMetric" and not m.get("corroborates")), None)
    ci = CM.find(doc, co2["usingIntensity"]) if co2 else None
    if ci:
        return {"region": zone, "name": z["name"], "gCO2PerKWh": ci["gCO2PerKWh"], "hour": (ci.get("validFrom") or "")[11:16],
                "estimated": bool(ci.get("estimated")), "source": ci.get("source")}
    now = ctx.grid_now(zone)
    return {"region": zone, "name": z["name"], "gCO2PerKWh": (now or {}).get("gCO2PerKWh"), "hour": None,
            "estimated": True, "source": (now or {}).get("source", "no value from Electricity Maps yet")}


def grids():
    """Every zone, with its intensity now when the cache has it (only zones in use are kept fresh)."""
    out = []
    for z in DOM.of_class("GridZone"):
        now = ctx.grid_now(z["id"]) if ctx.GH.CFG else None
        out.append({"region": z["id"], "name": z["name"] + ("" if not z.get("parent") else ""), "country": z.get("country"),
                    "gCO2PerKWh": (now or {}).get("gCO2PerKWh"), "source": (now or {}).get("source", "Electricity Maps; no value cached yet")})
    return sorted(out, key=lambda g: (g["name"]))


def new_session(developer, workspace=None, region="FR"):
    sid = "cs" + uuid.uuid4().hex[:8]
    zone = region or "FR"
    if not any(z["id"] == zone for z in DOM.of_class("GridZone")):
        raise KeyError("unknown grid zone %s" % zone)
    doc = CM.new_doc(sid, developer or "developer", workspace or "", ctx.device_context(zone), zone, ["OBJ-RIGHT-SIZE", "OBJ-FRUGAL"],
                     ctx.now(), "coding")
    doc["objects"][1]["instruments"].append("MI-ESTIMATE-TOOL")   # the editor's tools are estimated from their duration
    save(doc)
    return CM.session_obj(doc)


def _workflow(doc, wid):
    wf = CM.find(doc, wid)
    if not wf or wf["_class"] != "Core::Workflow":
        raise KeyError("no workflow %s" % wid)
    return wf


def start_workflow(sid, activity_type, command, input_text, file=None, language=None):
    doc = load(sid)
    s = CM.session_obj(doc)
    if not DOM.get(activity_type):
        raise KeyError("unknown activity type %s" % activity_type)
    wid = "w%d" % (len(CM.all_of(doc, "Core::Workflow")) + 1)
    act = CM.new_activity(doc, activity_type, [], CM.ms(), [("coding", "command", command), ("coding", "file", file), ("coding", "language", language)])
    wf = {"_class": "Core::Workflow", "id": wid, "issuedAt": CM.ms(), "input": (input_text or "")[:2000], "mode": "SEQUENTIAL",
          "steps": [], "rules": [r["id"] for r in DOM.of_class("CompositionRule")]}
    act["calls"].append(wf)
    save(doc)
    return {"workflow": wid, "activity": act["id"]}


def _summary(consumption):
    out = {"id": consumption["id"]}
    for m in consumption["metrics"]:
        if m.get("corroborates"):
            continue
        key = "energyWh" if m["_class"] == "Core::EnergyConsumptionMetric" else "co2g"
        out[key] = m["value"]
        if key == "energyWh":
            out.update(confidence=m["confidence"], source=m.get("source"))
    return out


def model_call(sid, wid, purpose, model, messages, max_tokens=400, parent=None):
    """Forwards a chat request to the local model, measures it and records it as a ModelCall step."""
    doc = load(sid)
    s = CM.session_obj(doc)
    wf = _workflow(doc, wid)
    act = CM.activity_of(doc, wid)
    ci = None   # priced from the zone's hourly intensity when the session is saved
    _require_local(model)
    prof = next((p for p in ctx.model_profiles() if p["name"] == model and p["installed"]), None)
    if not prof:
        raise KeyError("model %s is not installed" % model)
    payload = {"model": model, "messages": messages, "stream": False, "options": {"num_predict": max_tokens}}
    if prof.get("thinking"):
        payload["think"] = False
    with ctx.GEN_LOCK:
        run = ctx.METER.start()
        try:
            req = urllib.request.Request(ctx.OLLAMA + "/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=600))
        finally:
            e = ctx.METER.stop(run)
    rid = "%s.%d" % (wid, len(wf["steps"]) + 1)
    pid = CM.ensure_profile(doc, prof)
    last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    call = {"_class": "Core::ModelCall", "id": rid, "issuedAt": CM.ms(), "input": last[:2000], "purpose": purpose,
            "model": pid, "promptTokens": r.get("prompt_eval_count", 0), "outputTokens": r.get("eval_count", 0),
            "returns": CM.response(rid + "-T", r["message"]["content"], CM.metrics_for(doc, rid, e, purpose, ci))}
    wf["steps"].append(call)
    rctx = {"request": {"id": rid, "purpose": purpose, "outputTokens": call["outputTokens"], "promptTokens": call["promptTokens"]},
            "model": {"name": prof["name"], "sizeClass": prof["sizeClass"], "parameterSize": prof.get("parameterSize")},
            "type": CM.type_context(act["type"], DOM), "workflow": None, "event": None}
    obs = [CM.observe(doc, act, rule, text, about=rid) for rule, text in CM.apply_rules(s["objectives"], act["type"], rctx, DOM)]
    save(doc)
    return {"id": rid, "result": r["message"]["content"], "consumption": _summary(call["returns"]["consumption"]),
            "observations": [{"positive": o["positive"], "text": o["text"]} for o in obs]}


def tool_call(sid, wid, tool, duration_ms, input_text="", result="", parent=None):
    """Records a tool the extension ran (for example reading a file or listing problems). Its energy is estimated
    from its duration at an assumed power, so the workflow's total becomes HYBRID when its model calls are measured."""
    doc = load(sid)
    s = CM.session_obj(doc)
    wf = _workflow(doc, wid)
    ci = None   # priced from the zone's hourly intensity when the session is saved
    dur = max(0.0, float(duration_ms or 0)) / 1000.0
    e = {"wh": TOOL_WATTS * dur / 3600.0, "confidence": "ESTIMATED", "durationS": dur, "instrument": "MI-ESTIMATE-TOOL",
         "scope": "editor process", "allocationRule": None, "baselineSubtracted": False,
         "source": "tool ran %.3f s, at an assumed %.0f W for the editor process" % (dur, TOOL_WATTS)}
    rid = "%s.%d" % (wid, len(wf["steps"]) + 1)
    step = {"_class": "Core::ToolCall", "id": rid, "issuedAt": CM.ms(), "input": (input_text or "")[:2000],
            "toolName": tool, "returns": CM.response(rid + "-T", (result or "")[:4000], CM.metrics_for(doc, rid, e, "tool " + tool, ci))}
    wf["steps"].append(step)
    save(doc)
    return {"id": rid, "consumption": _summary(step["returns"]["consumption"])}


def end_workflow(sid, wid, result=""):
    doc = load(sid)
    s = CM.session_obj(doc)
    wf = _workflow(doc, wid)
    act = CM.activity_of(doc, wid)
    ci = None   # priced from the zone's hourly intensity when the session is saved
    wf["returns"] = {"_class": "Core::Response", "result": (result or "")[:4000],
                     "consumption": CM.compose(doc, wid, wf["steps"], wf["rules"], ci, DOM)}
    wctx = {"workflow": {"id": wid, "modelCalls": sum(st["_class"] == "Core::ModelCall" and st.get("purpose") != "activity recognition" for st in wf["steps"]),
                         "toolCalls": sum(st["_class"] == "Core::ToolCall" for st in wf["steps"]), "steps": len(wf["steps"])},
            "type": CM.type_context(act["type"], DOM), "request": None, "event": None}
    for rule, text in CM.apply_rules(s["objectives"], act["type"], wctx, DOM):
        CM.observe(doc, act, rule, text, about=wid)
    save(doc)
    return {"workflow": wid, "consumption": _summary(wf["returns"]["consumption"]), "steps": [
        {"id": st["id"], "kind": st["_class"].split("::")[1], "purpose": st.get("purpose") or st.get("toolName"),
         "model": st.get("model"), "consumption": _summary(st["returns"]["consumption"])} for st in wf["steps"]],
        "observations": [{"positive": o["positive"], "text": o["text"], "about": o.get("about")} for o in act["observations"]],
        "grid": grid(doc, wf["returns"]["consumption"]), "conformance": validate(doc)}


# ------------------------------------------------------------------ the chat

CHAT_SYSTEM = ("You are a concise coding assistant inside the developer's editor, running on a local model. The developer's open "
               "file is given with each message. When the developer asks you to change the open file (fix, refactor, format, add "
               "tests, ...), reply with one or two sentences saying what you changed, then the COMPLETE updated file in a single "
               "fenced code block, with nothing left out and the file's own indentation. When the developer only asks a question, answer briefly and do not "
               "repeat the file.")
EDITING_TYPES = {"fix_problem", "refactor_code", "format_code", "write_tests"}
_TYPE_VECTORS = {}
FOLLOW_UP = {"and", "also", "then", "but", "so", "ok", "okay", "thanks", "same", "again", "instead"}


def _type_vectors():
    """Embeddings of the coding activity types (name, description, examples), computed once with the local embedding model."""
    if not _TYPE_VECTORS:
        types = DOM.of_class("ActivityType")
        texts = ["search_document: %s %s Examples: %s" % (t["name"], t.get("description", ""), " / ".join(t.get("examples", []))) for t in types]
        emb = ctx.ollama("/api/embed", {"model": ctx.EMBED_MODEL, "input": texts}, timeout=120)["embeddings"]
        _TYPE_VECTORS.update({t["id"]: v for t, v in zip(types, emb)})
    return _TYPE_VECTORS


def _tool_step(doc, wid, n, t, ci):
    dur = max(0.0, float(t.get("durationMs") or 0)) / 1000.0
    e = {"wh": TOOL_WATTS * dur / 3600.0, "confidence": "ESTIMATED", "durationS": dur, "instrument": "MI-ESTIMATE-TOOL",
         "scope": "editor process", "allocationRule": None, "baselineSubtracted": False,
         "source": "tool ran %.3f s, at an assumed %.0f W for the editor process" % (dur, TOOL_WATTS)}
    rid = "%s.%d" % (wid, n)
    return {"_class": "Core::ToolCall", "id": rid, "issuedAt": CM.ms(), "input": str(t.get("input", ""))[:2000],
            "toolName": t["tool"], "returns": CM.response(rid + "-T", str(t.get("result", ""))[:4000], CM.metrics_for(doc, rid, e, "tool " + t["tool"], ci))}


def chat_turn(sid, prompt, model, editor=None, tools=None, emit=None):
    """One chat message, recorded like a learner's question in AIM-PRO, as a Workflow: the editor's tool calls that gathered
    the context (the open file, its problems), the recognition of the task (a ModelCall to the local embedding model) and the
    answer (a ModelCall to the chosen local model, streamed through `emit`). `editor` describes the open file: file, language,
    text, selection, selectionLines, problems."""
    emit = emit or (lambda ev: None)
    _require_local(model)
    doc = load(sid)
    s = CM.session_obj(doc)
    ci = None   # priced from the zone's hourly intensity when the session is saved
    editor = editor or {}
    prompt = (prompt or "").strip()
    if not prompt:
        raise KeyError("empty message")
    vectors = _type_vectors()

    # 1. recognition of the task, measured
    with ctx.GEN_LOCK:
        run = ctx.METER.start()
        try:
            v = ctx.ollama("/api/embed", {"model": ctx.EMBED_MODEL, "input": ["search_query: " + prompt]}, timeout=60)["embeddings"][0]
        finally:
            e_rec = ctx.METER.stop(run)
    scores = sorted(((ctx.cosine(v, vec), tid) for tid, vec in vectors.items()), reverse=True)
    (best, tid), second = scores[0], scores[1]
    chats = [a for a in CM.activities(doc) if CM.note(a, "command", "coding") == "chat"]
    last = chats[-1] if chats and s["activities"] and s["activities"][-1] is chats[-1] else None
    first = (re.findall(r"[a-z]+", prompt.lower()) or [""])[0]
    # A follow-up stays in the previous task: it opens with a follow-up word ("and how do I write one back?"), or no task
    # matches closely (the same threshold as the learner chat), unless it opens like a new request.
    continued = bool(last and not ctx.new_request(prompt) and (first in FOLLOW_UP or best < 0.56))
    if continued:
        tid = last["type"]
    binding = {"activity": tid, "score": round(best, 3), "margin": round(best - second[0], 3), "continued": continued,
               "uncertain": best - second[0] < ctx.TIE_MARGIN and not continued, "method": "embedding similarity (%s)" % ctx.EMBED_MODEL}
    tctx = CM.type_context(tid, DOM)
    editing = tid in EDITING_TYPES and bool(editor.get("text"))
    emit({"type": "intent", "activityType": tid, "activityName": tctx.get("name"), "binding": binding, "editing": editing})

    # 2. the activity (consecutive messages about the same kind of task share one) and the workflow
    if last and last["type"] == tid:
        act = last
    else:
        act = CM.new_activity(doc, tid, [], CM.ms(), [("coding", "command", "chat"), ("coding", "file", editor.get("file")),
                                                     ("coding", "language", editor.get("language"))])
    wid = "w%d" % (len(CM.all_of(doc, "Core::Workflow")) + 1)
    steps = [_tool_step(doc, wid, k + 1, t, ci) for k, t in enumerate(tools or [])]
    emb = CM.ensure_profile(doc, {"name": ctx.EMBED_MODEL, "sizeClass": "embedding", "inferenceMode": "SINGLE"})
    rid = "%s.%d" % (wid, len(steps) + 1)
    steps.append({"_class": "Core::ModelCall", "id": rid, "issuedAt": CM.ms(), "purpose": "activity recognition",
                  "model": emb, "returns": CM.response(rid + "-T", json.dumps(binding), CM.metrics_for(doc, rid, e_rec, "task recognition", ci))})
    wf = {"_class": "Core::Workflow", "id": wid, "issuedAt": CM.ms(), "input": prompt[:2000], "mode": "SEQUENTIAL", "steps": steps,
          "rules": [r["id"] for r in DOM.of_class("CompositionRule")]}
    act["calls"].append(wf)
    save(doc)

    # 3. the answer, with the open file and the earlier chat as context, streamed and measured
    history = []
    for a in chats:
        for w in a["calls"]:
            ans = next((st for st in (w or {}).get("steps", []) if st.get("purpose") == "answer"), None)
            if ans:
                history += [{"role": "user", "content": w["input"]}, {"role": "assistant", "content": ans["returns"].get("result", "")[:1500]}]
    parts = [prompt]
    if editor.get("text"):
        parts.append("Open file: %s (%s)." % (editor.get("file") or "untitled", editor.get("language") or "text"))
        if editor.get("selectionLines"):
            parts.append("The developer has selected lines %s:\n%s" % (editor["selectionLines"], (editor.get("selection") or "")[:3000]))
        if editor.get("indent"):
            parts.append("The file is indented with %s per level. Keep exactly this indentation in any code you write." % editor["indent"])
        if editor.get("problems"):
            parts.append("Problems the editor reports in this file:\n%s" % editor["problems"][:2000])
        parts.append("Content of %s:\n```%s\n%s\n```" % (editor.get("file") or "the file", editor.get("language") or "", editor["text"][:15000]))
    user = "\n\n".join(parts)
    prof = next(p for p in ctx.model_profiles() if p["name"] == model)
    payload = {"model": model, "messages": [{"role": "system", "content": CHAT_SYSTEM}] + history[-6:] + [{"role": "user", "content": user}],
               "stream": True, "options": {"num_predict": 1500 if editing else 500, "num_ctx": 8192}}
    if prof.get("thinking"):
        payload["think"] = False
    text, final = [], {}
    with ctx.GEN_LOCK:
        run = ctx.METER.start()
        try:
            req = urllib.request.Request(ctx.OLLAMA + "/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                for line in r:
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        text.append(piece)
                        emit({"type": "token", "text": piece})
                    if chunk.get("done"):
                        final = chunk
        finally:
            e = ctx.METER.stop(run)
    rid = "%s.%d" % (wid, len(steps) + 1)
    ans = {"_class": "Core::ModelCall", "id": rid, "issuedAt": CM.ms(), "input": user[:2000], "purpose": "answer",
           "model": CM.ensure_profile(doc, prof), "promptTokens": final.get("prompt_eval_count", 0), "outputTokens": final.get("eval_count", 0),
           "returns": CM.response(rid + "-T", "".join(text), CM.metrics_for(doc, rid, e, "answer", ci))}
    wf["steps"].append(ans)
    wf["returns"] = {"_class": "Core::Response", "result": ans["returns"]["result"],
                     "consumption": CM.compose(doc, wid, wf["steps"], wf["rules"], ci, DOM)}

    # 4. the coding model's rules, on the answer and on the whole turn
    rctx = {"request": {"id": ans["id"], "purpose": "answer", "outputTokens": ans["outputTokens"], "promptTokens": ans["promptTokens"]},
            "model": {"name": prof["name"], "sizeClass": prof["sizeClass"], "parameterSize": prof.get("parameterSize")},
            "type": tctx, "workflow": None, "event": None}
    obs = [CM.observe(doc, act, rule, t, about=ans["id"]) for rule, t in CM.apply_rules(s["objectives"], tid, rctx, DOM)]
    wctx = {"workflow": {"id": wid, "modelCalls": 1, "toolCalls": len(tools or []), "steps": len(wf["steps"])}, "type": tctx, "request": None, "event": None}
    obs += [CM.observe(doc, act, rule, t, about=wid) for rule, t in CM.apply_rules(s["objectives"], tid, wctx, DOM)]
    save(doc)
    out = {"type": "done", "workflow": wid, "activity": act["id"], "activityType": tid, "activityName": tctx.get("name"), "binding": binding,
           "editing": editing, "result": ans["returns"]["result"], "model": prof["name"], "consumption": _summary(wf["returns"]["consumption"]),
           "grid": grid(doc, wf["returns"]["consumption"]),
           "steps": [{"id": st["id"], "kind": st["_class"].split("::")[1], "purpose": st.get("purpose") or st.get("toolName"),
                      "model": st.get("model"), "consumption": _summary(st["returns"]["consumption"])} for st in wf["steps"]],
           "observations": [{"positive": o["positive"], "text": o["text"]} for o in obs]}
    emit(out)
    return out


def record_event(sid, wid, kind):
    """An ActivityEvent on the activity of a workflow, for example the developer applying the agent's change to the file."""
    doc = load(sid)
    act = CM.activity_of(doc, wid)
    if not act:
        raise KeyError("no workflow %s" % wid)
    ev = CM.add_event(doc, act, kind, about=wid)
    save(doc)
    return ev


def examples():
    return [{"type": t["id"], "name": t["name"], "text": t["examples"][0]} for t in DOM.of_class("ActivityType") if t.get("examples")]


def sessions():
    out = []
    for f in sorted(os.listdir(DIR)):
        if f.endswith(".json"):
            doc = ctx.load(os.path.join(DIR, f))
            s = CM.session_obj(doc)
            wfs = CM.all_of(doc, "Core::Workflow")
            tot = [m for w in wfs for m in (w.get("returns") or {}).get("consumption", {}).get("metrics", [])
                   if m["_class"] == "Core::EnergyConsumptionMetric" and not m.get("corroborates")]
            out.append({"id": s["id"], "developer": s["actor"], "workspace": s.get("context"), "startedAt": s["startedAt"],
                        "workflows": len(wfs), "energyWh": sum(m["value"] for m in tot)})
    return sorted(out, key=lambda x: x["startedAt"], reverse=True)


def session(sid):
    doc = load(sid)
    return {"doc": doc, "conformance": validate(doc), "types": {t["id"]: t["name"] for t in DOM.of_class("ActivityType")},
            "rules": {r["id"]: {"objective": r["evidences"], "positive": r["positive"]} for r in DOM.of_class("ObservationRule")},
            "objectives": {o["id"]: o["name"] for o in DOM.of_class("Objective")}}
