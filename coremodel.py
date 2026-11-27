"""Session records as instances of the one metamodel shared by every domain (models/core_metamodel.txt, built in Jjodel).

A session document holds a Core::Session, the Core::DeviceContext and the Core::AIModelProfiles it uses. The Session
contains its Activities and ConstraintViolations; an Activity contains its events, observations and requests (a
Workflow per learner question or coding command, or a ModelCall made by an agent); a Workflow contains its steps.
What belongs to one domain (the learner's role on a constraint, the file a command worked on) is an Annotation.
Observation rules are model elements (models/aimpro_model.json, models/coding_model.json) whose conditions are
evaluated here; nothing about competencies is hard-coded.
"""
import ast
import json
import os
import re
from datetime import datetime, timedelta

import conformance as K

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFORMS = "Core (models/core_metamodel.txt, the Jjodel metamodel 'sustainability')"


# ------------------------------------------------------------------ the AIM-PRO model (instances of the core)

class Domain:
    """The instances of the core a domain works with: the shared core instances plus the domain's own model."""

    def __init__(self, *files):
        self.objects = []
        for f in ("core_instances.json",) + files:
            with open(os.path.join(ROOT, "models", f), encoding="utf-8") as fh:
                self.objects += json.load(fh)["objects"]
        self.by_id = {o["id"]: o for o in self.objects}

    def get(self, oid):
        return self.by_id.get(oid)

    def of_class(self, cls):
        return [o for o in self.objects if o["_class"] == "Core::" + cls]


AIMPRO = Domain("aimpro_model.json")
AIM = {"objects": AIMPRO.objects}
BY_ID = AIMPRO.by_id


def aim(oid, dom=None):
    return (dom or AIMPRO).get(oid)


def of_class(cls, dom=None):
    return (dom or AIMPRO).of_class(cls)


# ------------------------------------------------------------------ condition language of ObservationRule
# A small, safe subset of Python expressions: and/or/not, comparisons, + - * /, attribute paths, literals.
# Attributes of a missing value are None; comparing None with < or > is false.

class _Missing:
    pass


def _get(v, name):
    if isinstance(v, dict):
        return v.get(name)
    return None


def _eval(n, ctx):
    if isinstance(n, ast.Expression):
        return _eval(n.body, ctx)
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Name):
        return ctx.get(n.id)
    if isinstance(n, ast.Attribute):
        return _get(_eval(n.value, ctx), n.attr)
    if isinstance(n, ast.BoolOp):
        vals = (_eval(x, ctx) for x in n.values)
        return all(vals) if isinstance(n.op, ast.And) else any(vals)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
        return not _eval(n.operand, ctx)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        v = _eval(n.operand, ctx)
        return -v if isinstance(v, (int, float)) else None
    if isinstance(n, ast.BinOp):
        a, b = _eval(n.left, ctx), _eval(n.right, ctx)
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return None
        ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b if b else None}
        f = ops.get(type(n.op))
        if f is None:
            raise ValueError("operator not allowed")
        return f()
    if isinstance(n, ast.Compare):
        left = _eval(n.left, ctx)
        for op, right_n in zip(n.ops, n.comparators):
            right = _eval(right_n, ctx)
            if isinstance(op, (ast.Eq, ast.Is)):
                ok = left == right
            elif isinstance(op, (ast.NotEq, ast.IsNot)):
                ok = left != right
            else:
                if left is None or right is None:
                    return False
                ok = {ast.Lt: left < right, ast.LtE: left <= right, ast.Gt: left > right, ast.GtE: left >= right}[type(op)]
            if not ok:
                return False
            left = right
        return True
    raise ValueError("expression element not allowed: %s" % type(n).__name__)


def evaluate(expr, ctx):
    return bool(_eval(ast.parse(expr, mode="eval"), ctx))


def render(template, ctx):
    def sub(m):
        v = ctx
        for part in m.group(1).split("."):
            v = _get(v, part)
        if v is None:
            return ""
        try:
            return format(v, m.group(2)[1:]) if m.group(2) else str(v)
        except (ValueError, TypeError):
            return str(v)
    return re.sub(r"\{([A-Za-z_][\w.]*)(:[^}]*)?\}", sub, template)


def apply_rules(objectives, type_id, ctx, dom=None):
    """The rules whose objective is pursued in this session and that apply to this activity type; returns
    (rule, text) for each rule whose condition holds."""
    out = []
    for r in of_class("ObservationRule", dom):
        if r["evidences"] not in objectives or (r["appliesTo"] and type_id not in r["appliesTo"]):
            continue
        if evaluate(r["condition"], ctx):
            out.append((r, render(r["message"], ctx)))
    return out


def type_context(type_id, dom=None):
    t = dict(aim(type_id, dom) or {"id": type_id, "name": type_id})
    t["sufficientModel"] = aim(t.get("sufficientModel"), dom) if t.get("sufficientModel") else None
    return t


# ------------------------------------------------------------------ session documents

def ms(t=None):
    return (t or datetime.now()).isoformat(timespec="milliseconds")


def annotation(source, key, value):
    return {"_class": "Core::Annotation", "source": source, "key": key, "value": str(value)}


def annotate(obj, source, key, value):
    if value not in (None, ""):
        obj.setdefault("annotations", []).append(annotation(source, key, value))
    return obj


def note(obj, key, source=None):
    """The value of an object's annotation with this key (and source), or None."""
    return next((a["value"] for a in (obj or {}).get("annotations", []) if a["key"] == key and (source is None or a.get("source") == source)), None)


def new_doc(sid, actor, context, device, zone, objectives, started, domain, constraint_ids=()):
    """A session of any domain: who acts (a learner, a developer), in which context (a scenario, a workspace), on which
    grid zone (an Electricity Maps zone, whose hourly carbon intensity prices the session's calls)."""
    dev = dict(device, _class="Core::DeviceContext")
    dev.pop("type", None)
    dev.pop("locationRegion", None)
    dev["zone"] = zone
    dev["deviceType"] = {"laptop": "LAPTOP", "desktop": "DESKTOP"}.get(str(dev.get("deviceType", "")).lower(), dev.get("deviceType"))
    s = {"_class": "Core::Session", "id": sid, "actor": actor, "startedAt": started, "device": dev["id"], "zone": zone,
         "objectives": list(objectives), "constraints": list(constraint_ids), "activities": [], "violations": [],
         "annotations": [annotation("core", "domain", domain)]}
    if context:
        s["context"] = context
    return {"_conformsTo": CONFORMS, "objects": [s, dev]}


def walk(x):
    """Every model object in x, contained ones included, in document order."""
    if isinstance(x, list):
        for v in x:
            yield from walk(v)
    elif isinstance(x, dict):
        if "_class" in x:
            yield x
        for k, v in x.items():
            if not k.startswith("_") and isinstance(v, (list, dict)):
                yield from walk(v)


def find(doc, oid):
    return next((o for o in walk(doc["objects"]) if o.get("id") == oid), None)


def session_obj(doc):
    return doc["objects"][0]


def domain_of(doc):
    return note(session_obj(doc), "domain", "core")


def all_of(doc, cls):
    return [o for o in walk(doc["objects"]) if o["_class"] == cls]


def ensure_profile(doc, p):
    """Adds the AIModelProfile of an installed model to the document the first time it is used."""
    pid = p["name"]
    if not find(doc, pid):
        o = {"_class": "Core::AIModelProfile", "id": pid, "name": p["name"], "sizeClass": p.get("sizeClass"),
             "inferenceMode": p.get("inferenceMode", "STREAMING"), "runsOn": session_obj(doc)["device"]}
        if p.get("parameterSize"):
            o["parameterSize"] = p["parameterSize"]
        if p.get("baselineWhPerToken"):
            o["baselineEnergyWhPerToken"] = p["baselineWhPerToken"]
        doc["objects"].insert(2, o)
    return pid


def _instrument(e):
    """The MeasurementInstrument (an instance in core_instances.json) behind a reading of the power meter."""
    if e.get("instrument"):
        return e["instrument"]
    if e["confidence"] != "MEASURED":
        return "MI-ESTIMATE-MODEL"
    return "MI-IOREPORT"


def metrics_for(doc, cid, e, label, ci=None, end=None):
    """The EnergyConsumptionMetric of a call, from a reading of the power meter. Its CO2EmissionMetric is added when the
    session is saved, from the hourly carbon intensity of the session's zone (grid_hourly.price); ci is not used."""
    end = end or datetime.now()
    start = end - timedelta(seconds=e["durationS"])
    en = {"_class": "Core::EnergyConsumptionMetric", "id": cid + "-E", "name": label + " energy", "unit": "Wh", "value": e["wh"],
          "confidence": e["confidence"], "source": "%s; %s" % (e["source"], e.get("scope") or ""), "startTime": ms(start), "endTime": ms(end),
          "scope": "PROCESS", "measuredBy": _instrument(e), "baselineSubtracted": bool(e.get("baselineSubtracted")),
          "measuredOn": session_obj(doc)["device"]}
    if e.get("allocationRule"):
        en["allocationRule"] = e["allocationRule"]
    return [en]


def response(cid, result, metrics, parts=None):
    r = {"_class": "Core::Response", "consumption": {"_class": "Core::Consumption", "id": cid, "metrics": metrics, "parts": parts or []}}
    if result is not None:
        r["result"] = result
    return r


def compose(doc, wid, steps, rule_ids, ci, dom=None):
    """Consumption of a workflow from its steps, by its CompositionRules. A total is MEASURED when all parts are
    measured, ESTIMATED when all are estimated, HYBRID otherwise; a step without a figure is flagged."""
    parts = [s["returns"]["consumption"] for s in steps if s.get("returns")]
    out = []
    energy = None
    for rid in rule_ids:
        rule = aim(rid, dom)
        cls = {"ENERGY": "Core::EnergyConsumptionMetric", "CO2": "Core::CO2EmissionMetric"}[rule["metricType"]]
        # A metric that corroborates another is a second measurement of the same call, not more energy.
        ms_ = [m for p in parts for m in p["metrics"] if m["_class"] == cls and not m.get("corroborates")]
        missing = len(parts) - len({p["id"] for p in parts if any(m["_class"] == cls and not m.get("corroborates") for m in p["metrics"])})
        vals = [m["value"] for m in ms_]
        if not vals:
            continue
        agg = {"SUM": sum, "MAX": max, "MIN": min, "AVG": lambda v: sum(v) / len(v)}[rule["operator"]](vals)
        confs = {m["confidence"] for m in ms_}
        conf = confs.pop() if len(confs) == 1 else "HYBRID"
        base = {"name": "%s of %s" % (rule["operator"].lower(), wid), "unit": ms_[0]["unit"], "value": agg, "confidence": conf,
                "source": "%s of %d step(s) by %s%s" % (rule["operator"].lower(), len(vals), rid,
                                                        "; %d step(s) without a figure" % missing if missing else ""),
                "startTime": min(m["startTime"] for m in ms_), "endTime": max(m["endTime"] for m in ms_)}
        if cls == "Core::EnergyConsumptionMetric":
            energy = dict(base, _class=cls, id=wid + "-E", scope="PROCESS",
                          baselineSubtracted=all(m.get("baselineSubtracted") for m in ms_), measuredOn=session_obj(doc)["device"])
            by = {m.get("measuredBy") for m in ms_}
            if len(by) == 1 and None not in by:
                energy["measuredBy"] = by.pop()
            out.append(energy)
        elif energy:
            out.append(dict(base, _class=cls, id=wid + "-C", derivedFrom=energy["id"],
                            usingIntensity=max(ms_, key=lambda m: m["value"])["usingIntensity"]))
    return {"_class": "Core::Consumption", "id": wid + "-T", "metrics": out, "parts": [p["id"] for p in parts]}


def new_activity(doc, type_id, constraint_ids, when, notes=None):
    """A new activity of the session; notes are (source, key, value) annotations."""
    s = session_obj(doc)
    a = {"_class": "Core::Activity", "id": "A%d" % (len(s["activities"]) + 1), "startedAt": when, "type": type_id,
         "constraints": list(constraint_ids), "events": [], "observations": [], "calls": []}
    for src, k, v in notes or []:
        annotate(a, src, k, v)
    s["activities"].append(a)
    return a


def open_activity(doc, type_id, constraint_ids, when, notes=None):
    """The activity a request belongs to: the last one if it has the same type, otherwise a new one."""
    s = session_obj(doc)
    last = s["activities"][-1] if s["activities"] else None
    if last and last["type"] == type_id:
        return last
    return new_activity(doc, type_id, constraint_ids, when, notes)


def activities(doc):
    return session_obj(doc)["activities"]


def activity_of(doc, rid):
    """The activity whose requests include rid (a workflow, or a call made directly in the activity)."""
    return next((a for a in activities(doc) if any(c["id"] == rid for c in a["calls"])), None)


def observe(doc, activity, rule, text, about=None, on=None):
    n = sum(len(a["observations"]) for a in activities(doc)) + 1
    o = {"_class": "Core::Observation", "id": "O%d" % n, "positive": rule["positive"], "text": text, "time": ms(), "by": rule["id"]}
    if about:
        o["about"] = about
    if on:
        o["on"] = on
    activity["observations"].append(o)
    return o


def add_event(doc, activity, kind, about=None):
    n = sum(len(a["events"]) for a in activities(doc)) + 1
    ev = {"_class": "Core::ActivityEvent", "id": "EV%d" % n, "kind": kind, "time": ms()}
    if about:
        ev["about"] = about
    activity["events"].append(ev)
    return ev


def violation(doc, constraint_id, request_id, phase, policy, value=None, note=None):
    n = len(all_of(doc, "Core::ConstraintViolation")) + 1
    v = {"_class": "Core::ConstraintViolation", "id": "V%d" % n, "phase": phase, "time": ms(), "policyApplied": policy,
         "constraint": constraint_id, "request": request_id}
    if value is not None:
        v["value"] = value
    if note:
        v["note"] = note
    session_obj(doc)["violations"].append(v)
    return v


def scenario_constraints(scenario):
    """The scenario's limits as SustainabilityConstraint objects (the scenario file keeps AIM-PRO's own format); whose
    consumption a limit counts (the learner's, an agent's) is an AIM-PRO annotation."""
    scope = {"SCENARIO": "SESSION", "INTERACTION": "REQUEST", "ACTIVITY": "ACTIVITY"}
    out = []
    for c in scenario.get("constraints", []):
        o = {"_class": "Core::SustainabilityConstraint", "id": c["id"], "metricType": c["metricType"], "operator": c["operator"],
             "threshold": float(c["threshold"]), "scope": scope[c["scope"]], "violationPolicy": c["violationPolicy"],
             "annotations": [annotation("aimpro", "role", c.get("role", "ANY"))]}
        if c.get("aggregation") and c["scope"] != "INTERACTION":
            o["aggregation"] = c["aggregation"]
        if c.get("targetActivity"):
            o["targetType"] = c["targetActivity"]
        out.append(o)
    return out


def validate(doc, scenario, extra=None):
    defs = AIMPRO.objects + scenario_constraints(scenario)
    idx = K.index_of(defs + doc["objects"], dict(extra or {}))
    return [e for o in doc["objects"] for e in K.check(o, None, idx)]
