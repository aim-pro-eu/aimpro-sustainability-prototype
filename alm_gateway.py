"""Gateway for the third domain: the agents of the AIM-PRO ALM prototype (aim-pro-eu/AIM-PRO-AILiteracy).

Their agents reach their models through an OpenAI-compatible endpoint here (/alm/v1/chat/completions). Each call is
checked against the domain's SustainabilityConstraints, forwarded to a local model (measured) or to a free model on
OpenRouter (estimated from tokens), checked again, and recorded as a Core::ModelCall in the Workflow of its run. One
session document per ALM context; the steps, retrievals and reviews of a run come from their event log (alm_events.py).
"""
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime

import coremodel as CM
import external_meter as XM
import gateway as G
import grid_hourly as GH

ctx = None   # the server module, set by server.py
DOM = CM.Domain("alm_model.json")
DIR = os.environ.get("ALM_DATA_DIR") or os.path.join(CM.ROOT, "data", "alm")
OPENROUTER = "https://openrouter.ai/api/v1"
TOKEN_FILE = os.path.expanduser("~/.config/aimpro/openrouter_token")
CLOUD_DEVICE = "DC-OPENROUTER"
TYPES = {"PREPARATION": "alm_preparation", "LEARNING": "alm_learning"}
HEADERS = {"run": "X-ALM-Run", "request": "X-ALM-Request", "context": "X-ALM-Context", "mode": "X-ALM-Mode",
           "agent": "X-ALM-Agent", "label": "X-ALM-Label"}
OPS = {"LT": lambda a, b: a < b, "LE": lambda a, b: a <= b, "EQ": lambda a, b: abs(a - b) < 1e-9,
       "GE": lambda a, b: a >= b, "GT": lambda a, b: a > b}
DEFAULT_TOKENS = 400
_locks, _guard = {}, threading.Lock()


class Refused(Exception):
    """A call the gateway does not forward, or that failed upstream; status is the HTTP status for the agent."""

    def __init__(self, status, message, code, note=None, reading=None):
        super().__init__(message)
        self.status, self.code = status, code
        self.note = note          # text safe to store when the message may echo a prompt (cloud calls)
        self.reading = reading    # energy reading of a local call that failed after it ran


def lock_for(sid):
    with _guard:
        return _locks.setdefault(sid, threading.Lock())


def sid_for(context_id):
    return "al" + hashlib.sha1(context_id.encode()).hexdigest()[:8]


def _path(sid):
    return os.path.join(DIR, sid + ".json")


def load(sid):
    return ctx.load(_path(sid))


def save(doc):
    os.makedirs(DIR, exist_ok=True)
    XM.save_doc(_path(CM.session_obj(doc)["id"]), doc, "alm")


def validate(doc):
    idx = CM.K.index_of(DOM.objects + doc["objects"])
    return [e for o in doc["objects"] for e in CM.K.check(o, None, idx)]


def meta_of(headers):
    """Run, request, context, mode, agent and label of a call, from the X-ALM-* headers the ALM copy adds."""
    m = {k: (headers.get(h) or "").strip() or None for k, h in HEADERS.items()}
    if not m["run"] or not m["context"]:
        raise Refused(400, "The call names no ALM run (X-ALM-Run, X-ALM-Context): use the aimpro profiles of the ALM copy.",
                      "missing_run")
    m["request"] = m["request"] or m["run"]
    return m


def session_doc(context_id):
    """The session document of an ALM context, created on first use."""
    sid = sid_for(context_id)
    if os.path.exists(_path(sid)):
        return load(sid)
    doc = CM.new_doc(sid, "alm-" + sid[2:], context_id, ctx.device_context("FR"), "FR", ["OBJ-ALM-FRUGAL"], ctx.now(), "alm",
                     [c["id"] for c in DOM.of_class("SustainabilityConstraint")])
    doc["objects"][1]["instruments"].append("MI-ESTIMATE-RETRIEVAL")
    return doc


def _last_workflow(doc):
    """The highest N among the workflow ids wN of the session (ids are not reused after a run is removed)."""
    nums = [int(m.group(1)) for w in CM.all_of(doc, "Core::Workflow") for m in [re.fullmatch(r"w(\d+)", w["id"])] if m]
    return max(nums, default=0)


def run_workflow(doc, meta):
    """The Activity of the request and the Workflow of the run, created when first seen (by a call or an event)."""
    type_id = TYPES.get(meta.get("mode") or "", "alm_unspecified")
    act = next((a for a in CM.activities(doc) if CM.note(a, "request", "alm") == meta["request"]), None)
    if act is None:
        cons = [c["id"] for c in DOM.of_class("SustainabilityConstraint") if c.get("targetType") in (None, type_id)]
        act = CM.new_activity(doc, type_id, cons, CM.ms(), [("alm", "request", meta["request"])])
    if meta.get("label") and CM.note(act, "label", "alm") is None:
        CM.annotate(act, "alm", "label", meta["label"])
    wf = next((c for c in act["calls"] if CM.note(c, "run", "alm") == meta["run"]), None)
    if wf is None:
        wf = {"_class": "Core::Workflow", "id": "w%d" % (_last_workflow(doc) + 1), "issuedAt": CM.ms(),
              "mode": "SEQUENTIAL", "steps": [], "rules": [r["id"] for r in DOM.of_class("CompositionRule")]}
        CM.annotate(wf, "alm", "run", meta["run"])
        act["calls"].append(wf)
    return act, wf


def limits(act):
    """The run-level energy limits of an activity."""
    return [c for c in (DOM.get(cid) for cid in act["constraints"])
            if c and c["scope"] == "WORKFLOW" and c["metricType"] == "ENERGY"]


def energy_of(consumption):
    m = next((m for m in (consumption or {}).get("metrics", [])
              if m["_class"] == "Core::EnergyConsumptionMetric" and not m.get("corroborates")), None)
    return m["value"] if m else None


def workflow_wh(wf):
    return sum(energy_of(st["returns"]["consumption"]) or 0.0 for st in wf["steps"] if st.get("returns"))


def require_local(name):
    G._require_local(name)


def openrouter_token():
    try:
        with open(TOKEN_FILE, encoding="utf-8") as f:
            token = f.read().strip()
    except OSError:
        token = ""
    if not token:
        raise Refused(503, "No OpenRouter token: put one in %s (chmod 600)." % TOKEN_FILE, "no_token")
    return token


def _post(url, body, headers, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=dict(headers, **{"Content-Type": "application/json"}))
    tls = GH._tls() if url.startswith("https:") else None   # this Python may ship without root certificates
    with urllib.request.urlopen(req, timeout=timeout, context=tls) as r:
        return json.load(r)


def is_cloud(model):
    return model.startswith("openrouter/")


def local_profile(name):
    return next((p for p in ctx.model_profiles() if p["name"] == name and p.get("installed")), None)


def scale_of(model):
    """(reference model, its measured Wh per output token, ratio of active parameters) for a cloud model; None when
    its active parameters are not published or the reference model is not installed (its calls then get tokens only)."""
    p = DOM.get(model)
    active = CM.note(p, "activeParamsB", "alm") if p else None
    ref = local_profile(CM.note(p, "referenceModel", "alm")) if active else None
    if not ref or not ref.get("paramsB"):
        return None
    return ref["name"], ref["baselineWhPerToken"], float(active) / ref["paramsB"]


def wh_per_token(model):
    if is_cloud(model):
        s = scale_of(model)
        return s[1] * s[2] if s else None
    p = local_profile(model)
    return p["baselineWhPerToken"] if p else None


def _error_kind(raw):
    """The provider's error code or type (a short word) from an error body, or None."""
    try:
        err = json.loads(raw).get("error")
    except (ValueError, AttributeError):
        return None
    if not isinstance(err, dict):
        return None
    for k in ("type", "code"):
        v = err.get(k)
        if isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", v) and not v.isdigit():
            return v
    return None


def forward(model, body):
    """The chat completion of a local model (Ollama's OpenAI-compatible API) or of a free model on OpenRouter."""
    cloud = is_cloud(model)
    b = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
    if cloud:
        if ":online" in model:
            raise Refused(400, "%s is a paid web-search variant; only free models are used." % model, "not_free")
        for k in ("plugins", "web_search_options"):
            b.pop(k, None)
    try:
        if cloud:
            b.update(model=model[len("openrouter/"):], provider={"max_price": {"prompt": 0, "completion": 0}})
            return _post(OPENROUTER + "/chat/completions", b, {"Authorization": "Bearer " + openrouter_token()})
        try:
            require_local(model)
        except KeyError as e:
            raise Refused(400, str(e.args[0]), "not_local")
        b["model"] = model
        return _post(ctx.OLLAMA + "/v1/chat/completions", b, {})
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        note = None
        if cloud:   # the provider's text may echo the prompt: only the status and its error type are kept
            note = " ".join(x for x in ("upstream", str(e.code), _error_kind(text)) if x)
        raise Refused(e.code, text[:500], "upstream", note)
    except urllib.error.URLError as e:
        raise Refused(502, "upstream unreachable: %s" % e.reason, "upstream")
    except (OSError, ValueError) as e:   # timeouts, resets, a reply that is not JSON
        raise Refused(502, "upstream failed: %s: %s" % (type(e).__name__, e), "upstream",
                      "upstream failed: %s" % type(e).__name__ if cloud else None)


def cloud_estimate(model, resp, seconds):
    s = scale_of(model)
    out = ((resp or {}).get("usage") or {}).get("completion_tokens")
    if not s or not out:
        return None
    ref, per, ratio = s
    return {"wh": out * per * ratio, "confidence": "ESTIMATED", "durationS": seconds, "instrument": "MI-ESTIMATE-SCALED",
            "scope": "provider", "baselineSubtracted": False,
            "source": "%d output tokens x %.6g Wh per token measured here for %s x %.3g (ratio of active parameters)" % (out, per, ref, ratio)}


def call_upstream(model, body):
    """(response, energy reading or None, start). A local call is measured with the power meter, one at a time; a
    cloud call is estimated from its output tokens."""
    started = datetime.now()
    if not is_cloud(model):
        with ctx.GEN_LOCK:
            run = ctx.METER.start()
            try:
                resp = forward(model, body)
            except Refused as r:
                r.reading = ctx.METER.stop(run)
                raise
            except BaseException:
                ctx.METER.stop(run)
                raise
            e = ctx.METER.stop(run)
        return resp, e, started
    t0 = time.time()
    resp = forward(model, body)
    return resp, cloud_estimate(model, resp, time.time() - t0), started


def ensure_cloud(doc, model):
    """The cloud device (data centre not disclosed) and, for a model the domain does not describe, its profile."""
    p = DOM.get(model)
    if not CM.find(doc, CLOUD_DEVICE):
        d = {"_class": "Core::DeviceContext", "id": CLOUD_DEVICE, "deviceType": "CLOUD_VM", "instruments": ["MI-ESTIMATE-SCALED"]}
        CM.annotate(d, "alm", "provider", "OpenRouter; the data centre of a call is not disclosed")
        doc["objects"].insert(2, d)
    zone = CM.note(p, "assumedZone", "alm") if p else None
    if zone:
        CM.find(doc, CLOUD_DEVICE)["zone"] = zone
    if not p and not CM.find(doc, model):
        doc["objects"].insert(3, {"_class": "Core::AIModelProfile", "id": model, "name": model, "inferenceMode": "SINGLE",
                                  "runsOn": CLOUD_DEVICE})
    return model


def _last_user(messages):
    m = next((m for m in reversed(messages or []) if m.get("role") == "user"), {})
    c = m.get("content", "")
    return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))


def record_call(doc, wf, meta, model, body, resp, e, started, error=None):
    """A ModelCall step of the run. Prompt and answer are kept for local calls only."""
    cloud = is_cloud(model)
    pid = ensure_cloud(doc, model) if cloud else CM.ensure_profile(doc, local_profile(model) or {"name": model})
    rid = "%s.%d" % (wf["id"], len(wf["steps"]) + 1)
    usage = (resp or {}).get("usage") or {}
    call = {"_class": "Core::ModelCall", "id": rid, "issuedAt": CM.ms(started), "purpose": meta.get("agent") or "agent",
            "model": pid, "promptTokens": usage.get("prompt_tokens", 0), "outputTokens": usage.get("completion_tokens", 0)}
    if not cloud:
        call["input"] = _last_user(body.get("messages"))[:2000]
    if resp is not None or e:
        metrics = CM.metrics_for(doc, rid, e, call["purpose"]) if e else []
        if cloud and metrics:
            metrics[0]["measuredOn"] = CLOUD_DEVICE
        msg = ((resp or {}).get("choices") or [{}])[0].get("message") or {}
        text = None if cloud or resp is None else (msg.get("content") or "")[:4000]
        call["returns"] = CM.response(rid + "-T", text, metrics)
    for k, v in (("agent", meta.get("agent")), ("route", "openrouter" if cloud else "local"), ("error", error)):
        CM.annotate(call, "alm", k, v)
    wf["steps"].append(call)
    return call


def check_before(act, wf, model, max_tokens):
    """Model and token cap to use after the run's limits, what each violated limit did, and whether the call is
    blocked: (model, max_tokens, [(constraint, policy, value, note)], blocked)."""
    done = []
    for c in limits(act):
        tokens = max_tokens or (DOM.get(act["type"]) or {}).get("expectedOutputTokens") or DEFAULT_TOKENS
        value = workflow_wh(wf) + (wh_per_token(model) or 0.0) * tokens
        if OPS[c["operator"]](value, c["threshold"]):
            continue
        policy = c["violationPolicy"]
        if policy == "BLOCK":
            done.append((c, policy, value, "call blocked"))
            return model, max_tokens, done, True
        if policy == "SUBSTITUTE":
            subs = dict(p.split("=", 1) for p in (CM.note(c, "substitute", "alm") or "").replace(" ", "").split(";") if "=" in p)
            sub = subs.get(model) or (subs.get("openrouter/*") if is_cloud(model) else None)
            if sub and local_profile(sub) is None:
                done.append((c, "WARN", value, "substitute %s is not installed; the call goes to %s" % (sub, model)))
                continue
            if sub:
                done.append((c, policy, value, "%s instead of %s" % (sub, model)))
                model = sub
                continue
        if policy == "DEGRADE":
            cap = int(CM.note(c, "maxTokens", "alm") or 120)
            done.append((c, policy, value, "output capped at %d tokens" % cap))
            max_tokens = min(max_tokens or cap, cap)
            continue
        done.append((c, "WARN", value, "expected run total above the limit"))
    return model, max_tokens, done, False


def check_after(doc, act, wf, rid):
    """A warning, the first time the run's total passes a limit."""
    total = workflow_wh(wf)
    ids = {st["id"] for st in wf["steps"]}
    for c in limits(act):
        if OPS[c["operator"]](total, c["threshold"]):
            continue
        if any(v["constraint"] == c["id"] and v["phase"] == "after" and v["request"] in ids for v in CM.session_obj(doc)["violations"]):
            continue
        CM.violation(doc, c["id"], rid, "after", "WARN", total, "run total above the limit")


def chat_completion(body, headers):
    """One chat completion of an ALM agent: checked, forwarded, measured or estimated, checked again, recorded.
    Returns the upstream's OpenAI-style response, or raises Refused."""
    meta = meta_of(headers)
    if body.get("stream"):
        raise Refused(400, "Streaming is not supported here; set stream = false in the aimpro profiles.", "stream")
    sid = sid_for(meta["context"])
    asked = body.get("max_tokens") or body.get("max_completion_tokens")
    with lock_for(sid):
        doc = session_doc(meta["context"])
        act, wf = run_workflow(doc, meta)
        model, cap, done, blocked = check_before(act, wf, body["model"], asked)
        if blocked:
            call = record_call(doc, wf, meta, model, body, None, None, datetime.now(), "blocked by a sustainability constraint")
            for c, policy, value, note in done:
                CM.violation(doc, c["id"], call["id"], "before", policy, value, note)
            save(doc)
            raise Refused(403, "Blocked by sustainability constraint %s: the run would use %.3f Wh." % (done[-1][0]["id"], done[-1][2]),
                          "sustainability_constraint")
    b = dict(body)
    if cap and cap != asked:
        b.pop("max_completion_tokens", None)
        b["max_tokens"] = cap
    failure = None
    try:
        resp, e, started = call_upstream(model, b)
    except Refused as r:
        resp, e, started, failure = None, r.reading, datetime.now(), r
    with lock_for(sid):
        doc = session_doc(meta["context"])
        act, wf = run_workflow(doc, meta)
        call = record_call(doc, wf, meta, model, b, resp, e, started, (failure.note or str(failure)) if failure else None)
        for c, policy, value, note in done:
            CM.violation(doc, c["id"], call["id"], "before", policy, value, note)
        check_after(doc, act, wf, call["id"])
        save(doc)
    if failure:
        raise failure
    return resp
