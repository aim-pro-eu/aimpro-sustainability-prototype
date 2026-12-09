#!/usr/bin/env python3
"""AIM-PRO sustainability prototype.

A small local server (standard library only) that
  - loads the Sustainability metamodel and a catalogue of learning activities,
  - lets an educator save a learning scenario with sustainability constraints,
  - runs a learner session against a local Ollama model,
  - fills a runtime model (AIInteraction, EnergyConsumptionMetric,
    CO2EmissionMetric, SessionFootprint) for every interaction,
  - derives the feedback, the constraint checks and the class view from it.

Everything runs offline. Ollama must be running on localhost.
"""
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(ROOT, "static")
DATA = os.path.join(ROOT, "data")
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
EMBED_MODEL = "nomic-embed-text"
PORT = int(os.environ.get("PORT", "8770"))

for d in ("scenarios", "sessions"):
    os.makedirs(os.path.join(DATA, d), exist_ok=True)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


METAMODEL = load(os.path.join(ROOT, "models", "metamodel.json"))
CATALOGUE = load(os.path.join(ROOT, "models", "catalogue.json"))
ACTIVITIES = {a["id"]: a for a in CATALOGUE["activities"]}
COMPETENCIES = {c["id"]: c for c in CATALOGUE["competencies"]}
ZONES = {z["code"]: z for z in CATALOGUE["gridZones"]}      # Electricity Maps zones; their hourly intensity is in GH
BASELINE_FILE = os.path.join(DATA, "baselines.json")


def now():
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- Ollama

def ollama(path, payload=None, timeout=300):
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_params(s):
    m = re.match(r"([\d.]+)\s*([BM])", s or "")
    if not m:
        return None
    return float(m.group(1)) * (1.0 if m.group(2) == "B" else 0.001)


def model_profiles():
    """AIModelProfile objects: one per installed chat model, plus reference ones."""
    base = load(BASELINE_FILE) if os.path.exists(BASELINE_FILE) else {}
    out = []
    try:
        tags = ollama("/api/tags", timeout=5)["models"]
    except Exception:
        tags = []
    for t in tags:
        if "completion" not in t.get("capabilities", ["completion"]):
            continue
        psize = t["details"].get("parameter_size", "")
        b = parse_params(psize)
        cls = "small" if (b is not None and b <= 9) else "large"
        learned = base.get(t["name"])
        out.append({
            "type": "AIModelProfile", "name": t["name"], "parameterSize": psize,
            "paramsB": b, "sizeClass": cls, "inferenceMode": "STREAMING", "installed": True,
            "thinking": "thinking" in t.get("capabilities", []),
            "baselineWhPerToken": learned["whPerToken"] if learned else CATALOGUE["defaultBaselines"][cls],
            "baselineSource": ("mean of %d measured interactions on this device" % learned["n"]) if learned
                              else "default assumption, no measurement yet",
        })
    if not any(m["sizeClass"] == "small" for m in out):
        for r in CATALOGUE["referenceModels"]:
            out.append(dict(r, type="AIModelProfile", paramsB=parse_params(r["parameterSize"]),
                            inferenceMode="STREAMING", baselineSource=r["note"]))
    return out


def learn_baseline(model, wh, tokens):
    base = load(BASELINE_FILE) if os.path.exists(BASELINE_FILE) else {}
    b = base.get(model, {"whPerToken": 0.0, "n": 0})
    b["whPerToken"] = (b["whPerToken"] * b["n"] + wh / tokens) / (b["n"] + 1)
    b["n"] += 1
    base[model] = b
    save(BASELINE_FILE, base)


# ------------------------------------------------- measurement component

def cpu_seconds():
    """CPU time used so far by all processes, and by the Ollama processes."""
    total = runner = 0.0
    try:
        out = subprocess.run(["ps", "-Ao", "time=,comm="], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return None
    for line in out.splitlines():
        t, _, comm = line.strip().partition(" ")
        try:
            days, _, rest = t.rpartition("-")
            sec = 0.0
            for part in rest.split(":"):
                sec = sec * 60 + float(part)
            sec += 86400 * int(days or 0)
        except ValueError:
            continue
        total += sec
        if "ollama" in comm.lower():
            runner += sec
    return total, runner


class PowerMeter:
    """Energy attributed to a model call on a machine that is doing other things.

    Allocation rule: GPU, memory and neural engine energy above their idle level,
    plus the part of the CPU energy that matches the Ollama processes' share of
    CPU time over the interval.
    """
    NOMINAL_W = 30.0   # used only when the counters are unavailable
    RULE = ("GPU, memory and neural engine energy above their idle level, plus the share of CPU energy "
            "equal to the model runner's share of CPU time")

    def __init__(self):
        self.idle = deque(maxlen=20)   # watts per part, when no model call is running
        self.busy = 0
        self.last_busy_end = 0.0
        self.last_w = None
        try:
            from ioreport import EnergyCounters
            self.counters = EnergyCounters()
        except Exception as e:
            print("energy counters unavailable, figures will be estimates (%s)" % e, file=sys.stderr)
            self.counters = None
        self.available = self.counters is not None
        if self.available:
            threading.Thread(target=self._idle_loop, daemon=True).start()

    def _idle_loop(self):
        while True:
            quiet = self.busy == 0 and time.time() - self.last_busy_end > 6
            a, t = self.counters.sample(), time.time()
            time.sleep(2)
            if quiet and self.busy == 0:
                dt = time.time() - t
                parts = self.counters.joules(a, self.counters.sample())["parts"]
                self.idle.append({k: v / dt for k, v in parts.items()})
            time.sleep(1)

    def idle_part(self, part):
        vals = [s.get(part, 0.0) for s in self.idle]
        return statistics.median(vals) if vals else None

    def idle_w(self):
        vals = [sum(v for k, v in s.items() if k != "cpu") for s in self.idle]
        return statistics.median(vals) if vals else None

    def start(self):
        self.busy += 1
        return {"t0": time.time(), "a": self.counters.sample() if self.available else None,
                "cpu": cpu_seconds() if self.available else None,
                "idle": {p: self.idle_part(p) for p in ("gpu", "dram", "gpu_sram", "ane")}}

    def stop(self, run):
        dur = time.time() - run["t0"]
        j = self.counters.joules(run["a"], self.counters.sample()) if self.available else None
        cpu1 = cpu_seconds() if self.available else None
        self.busy -= 1
        self.last_busy_end = time.time()
        if j is None or run["cpu"] is None or cpu1 is None or run["idle"]["gpu"] is None:
            return self.estimate(dur)
        parts = j["parts"]
        d_total, d_runner = cpu1[0] - run["cpu"][0], cpu1[1] - run["cpu"][1]
        share = min(1.0, max(0.0, d_runner / d_total)) if d_total > 0 else 0.0
        cpu_j = parts.get("cpu", 0.0) * share
        other = {p: max(0.0, parts.get(p, 0.0) - (run["idle"][p] or 0.0) * dur) for p in ("gpu", "dram", "gpu_sram", "ane")}
        net = cpu_j + sum(other.values())
        self.last_w = net / dur if dur > 0.5 else self.last_w
        return {
            "wh": net / 3600.0, "confidence": "MEASURED", "durationS": dur,
            "measurementSource": "IOReport Energy Model counters (the source powermetrics reads)",
            "scope": "chip only. Screen, storage and power supply losses are not included",
            "allocationRule": self.RULE, "baselineSubtracted": True,
            "source": "over %.1f s: GPU %.0f J and memory %.0f J above idle, CPU %.0f J (%.0f%% of %.0f J)" % (
                dur, other["gpu"] + other["gpu_sram"], other["dram"], cpu_j, 100 * share, parts.get("cpu", 0.0)),
        }

    def estimate(self, dur, what="generation"):
        w = self.last_w or self.NOMINAL_W
        return {
            "wh": w * dur / 3600.0, "confidence": "ESTIMATED", "durationS": dur,
            "measurementSource": "duration x power", "scope": "chip", "allocationRule": None,
            "baselineSubtracted": True,
            "source": "%s lasted %.2f s, at %.0f W (%s)" % (
                what, dur, w, "last measured value" if self.last_w else "nominal value"),
        }


METER = PowerMeter()
GEN_LOCK = threading.Lock()


# ------------------------------------------------------------ intent agent

def cosine(a, b):
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return num / den if den else 0.0


class IntentAgent:
    """Binds a prompt to an Activity of the scenario.

    A small embedding model is used on purpose: the agent that teaches sobriety
    should not itself need a large model. Its consumption is recorded too.
    """

    def __init__(self):
        self.vectors = {}
        self.prompt_vectors = {}   # session id -> list of (interaction id, vector)
        self.ok = False
        try:
            texts = ["search_document: %s %s Examples: %s" % (a["name"], a["description"], " / ".join(a["examples"]))
                     for a in CATALOGUE["activities"]]
            emb = ollama("/api/embed", {"model": EMBED_MODEL, "input": texts}, timeout=120)["embeddings"]
            self.vectors = {a["id"]: v for a, v in zip(CATALOGUE["activities"], emb)}
            self.ok = True
        except Exception as e:
            print("intent agent: embedding model unavailable, using keywords (%s)" % e, file=sys.stderr)

    def bind(self, prompt, allowed):
        t0 = time.time()
        if self.ok:
            try:
                v = ollama("/api/embed", {"model": EMBED_MODEL, "input": ["search_query: " + prompt]}, timeout=60)["embeddings"][0]
                scores = sorted(((cosine(v, self.vectors[a]), a) for a in allowed), reverse=True)
                best, aid = scores[0]
                margin = best - scores[1][0] if len(scores) > 1 else best
                return {"activity": aid, "score": round(best, 3), "margin": round(margin, 3),
                        "second": scores[1][1] if len(scores) > 1 else None, "scores": {a: x for x, a in scores},
                        "method": "embedding similarity (%s)" % EMBED_MODEL,
                        "durationS": time.time() - t0, "vector": v}
            except Exception:
                pass
        words = set(re.findall(r"[a-z]+", prompt.lower()))
        best, aid = -1, allowed[0]
        for a in allowed:
            act = ACTIVITIES[a]
            ref = set(re.findall(r"[a-z]+", (act["name"] + " " + act["description"] + " " + " ".join(act["examples"])).lower()))
            s = len(words & ref) / (len(words) or 1)
            if s > best:
                best, aid = s, a
        return {"activity": aid, "score": round(best, 3), "margin": 0, "method": "keyword overlap",
                "durationS": time.time() - t0, "vector": None}

    def repeated(self, sid, vector):
        if vector is None:
            return None
        best = (0.0, None)
        for iid, v in self.prompt_vectors.get(sid, []):
            c = cosine(vector, v)
            if c > best[0]:
                best = (c, iid)
        return best if best[0] >= 0.90 else None

    def remember(self, sid, iid, vector):
        if vector is not None:
            self.prompt_vectors.setdefault(sid, []).append((iid, vector))


AGENT = IntentAgent()


# ------------------------------------------------------------ constraints

OPS = {"LT": lambda a, b: a < b, "LE": lambda a, b: a <= b, "EQ": lambda a, b: abs(a - b) < 1e-9,
       "GE": lambda a, b: a >= b, "GT": lambda a, b: a > b}
OP_SIGN = {"LT": "<", "LE": "≤", "EQ": "=", "GE": "≥", "GT": ">"}
METRIC_CLASS = {"ENERGY": "EnergyConsumptionMetric", "CO2": "CO2EmissionMetric"}


def describe_constraint(c):
    where = {"SCENARIO": "over the whole scenario", "INTERACTION": "per interaction",
             "ACTIVITY": "per activity"}[c["scope"]]
    if c.get("targetActivity") and c["scope"] != "SCENARIO":
        where = ("in '%s'" if c["scope"] == "ACTIVITY" else "per interaction in '%s'") % ACTIVITIES[c["targetActivity"]]["name"]
    who = {"LEARNER": "learner", "EDUCATOR": "educator", "AGENT": "agent", "ANY": "all actors"}[c.get("role", "ANY")]
    agg = "" if c["scope"] == "INTERACTION" else (" (%s)" % c.get("aggregation", "SUM").lower())
    return "%s %s%s, %s %s %g %s" % ("CO2" if c["metricType"] == "CO2" else "Energy", where, agg, who,
                                     OP_SIGN[c["operator"]], c["threshold"], c.get("unit", ""))


def applies(c, activity):
    return not (c.get("targetActivity") and c["scope"] != "SCENARIO" and c["targetActivity"] != activity)


def constraint_value(session, c, activity, interaction_id):
    rows = [m for m in session["metrics"] if m["type"] == METRIC_CLASS.get(c["metricType"])
            and (c.get("role", "ANY") == "ANY" or m["consumer"] == c.get("role"))]
    if c["scope"] == "ACTIVITY":
        target = c.get("targetActivity") or activity
        rows = [m for m in rows if m["activity"] == target]
    elif c["scope"] == "INTERACTION":
        rows = [m for m in rows if m["interaction"] == interaction_id]
    vals = [m["value"] for m in rows]
    if not vals:
        return 0.0
    if c.get("aggregation") == "AVG" and c["scope"] != "INTERACTION":
        per = {}
        for m in rows:
            per[m["interaction"]] = per.get(m["interaction"], 0) + m["value"]
        return statistics.mean(per.values())
    return sum(vals)


def check_constraints(session, scenario, activity, interaction_id):
    out = []
    for c in scenario["constraints"]:
        if c["metricType"] not in METRIC_CLASS or not applies(c, activity):
            continue
        v = constraint_value(session, c, activity, interaction_id)
        out.append({"id": c["id"], "text": describe_constraint(c), "value": v, "threshold": c["threshold"],
                    "unit": c.get("unit", ""), "holds": OPS[c["operator"]](v, c["threshold"]),
                    "policy": c["violationPolicy"], "scope": c["scope"]})
    return out


# ------------------------------------------------------------ session model

import coremodel as CM  # noqa: E402  (sessions are instances of the generic core metamodel)
import external_meter as XM  # noqa: E402  (a second energy source, read from a local time-series store)
import grid_hourly as GH  # noqa: E402  (the grid's carbon intensity at the hour of each call, Electricity Maps)


def session_path(sid):
    return os.path.join(DATA, "sessions", re.sub(r"[^\w-]", "", sid) + ".json")


def scenario_path(sid):
    return os.path.join(DATA, "scenarios", re.sub(r"[^\w-]", "", sid) + ".json")


def device_context(region):
    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, timeout=2).stdout.strip()
        except Exception:
            return ""
    chip = sysctl("machdep.cpu.brand_string") or "unknown"
    mem = sysctl("hw.memsize")
    return {"type": "DeviceContext", "id": "DeviceContext_0", "deviceType": "laptop", "cpuClass": chip,
            "gpuClass": chip + " (integrated)", "ramGb": round(int(mem) / 2**30) if mem.isdigit() else None,
            "zone": region,
            "instruments": (["MI-IOREPORT"] if METER.available else []) + (["MI-POWERMETRICS"] if XM.STORE else []) + ["MI-ESTIMATE-MODEL"]}


def new_session(scenario, learner):
    sid = "s" + uuid.uuid4().hex[:8]
    doc = CM.new_doc(sid, learner or "learner", scenario["id"], device_context(scenario["region"]), scenario["region"],
                     scenario["greenCompetencies"], now(), "aimpro", [c["id"] for c in scenario.get("constraints", [])])
    save_doc(doc)
    return view_of(doc, scenario)


def save_doc(doc):
    XM.save_doc(session_path(CM.session_obj(doc)["id"]), doc, "aimpro")


def load_doc(sid):
    return load(session_path(sid))


def load_session(sid, scenario=None, profiles=None):
    """The page view of a session, derived from its core model."""
    return view_of(load_doc(sid), scenario, profiles)


def all_sessions(scenario_id=None):
    d = os.path.join(DATA, "sessions")
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            doc = load(os.path.join(d, f))
            if not scenario_id or CM.session_obj(doc).get("context") == scenario_id:
                out.append(doc)
    return out


def _legacy_metric(m, rid, activity, consumer):
    out = {"type": m["_class"].split("::")[1], "id": m["id"], "name": m.get("name"), "unit": m.get("unit"), "value": m["value"],
           "confidence": m["confidence"], "source": m.get("source"), "startTime": (m.get("startTime") or "")[:19],
           "endTime": (m.get("endTime") or "")[:19], "activity": activity, "consumer": consumer, "interaction": rid}
    for k in ("measuredOn", "derivedFrom", "usingIntensity", "allocationRule", "baselineSubtracted", "measuredBy", "scope"):
        if k in m:
            out[k] = m[k]
    return out


def view_of(doc, scenario=None, profiles=None):
    """Derives, from the core model of a session, the record the pages and the agents read. Nothing here is stored."""
    s = CM.session_obj(doc)
    scenario = scenario or load(scenario_path(s["context"]))
    dev = CM.find(doc, s["device"])
    socratic = scenario.get("tutorStyle", "socratic") == "socratic"
    profiles = profiles if profiles is not None else model_profiles()
    prof = {p["name"]: p for p in profiles}
    cons = {c["id"]: c for c in scenario.get("constraints", [])}
    rules = {r["id"]: r for r in CM.of_class("ObservationRule")}
    viols = CM.all_of(doc, "Core::ConstraintViolation")
    acts = CM.activities(doc)
    act_of = {c["id"]: a for a in acts for c in a["calls"]}
    obs_about = {}
    observations = []
    for a in acts:
        for o in a["observations"]:
            v = {"competency": rules[o["by"]]["evidences"], "interaction": o.get("about"), "positive": o["positive"],
                 "text": o["text"], "time": o["time"][:19], "rule": o["by"]}
            observations.append(v)
            if o.get("about") and not o.get("on"):   # feedback on an answer; observations of events are listed apart
                obs_about.setdefault(o["about"], []).append(v)
    interactions, metrics = [], []
    for o in (c for a in acts for c in a["calls"]):
        if o["_class"] not in ("Core::Workflow", "Core::ModelCall"):
            continue
        act = act_of.get(o["id"])
        atype = act["type"] if act else None
        if o["_class"] == "Core::ModelCall":       # a call by an agent outside the learner's questions
            for m in (o.get("returns") or {}).get("consumption", {}).get("metrics", []):
                if not m.get("corroborates"):
                    metrics.append(_legacy_metric(m, None, atype, "AGENT"))
            continue
        steps = {st.get("purpose"): st for st in o["steps"]}
        rec, ans = steps.get("activity recognition"), steps.get("answer")
        for st in o["steps"]:
            for m in (st.get("returns") or {}).get("consumption", {}).get("metrics", []):
                if not m.get("corroborates"):
                    metrics.append(_legacy_metric(m, o["id"], atype, "LEARNER" if st is ans else "AGENT"))
        binding = json.loads(rec["returns"]["result"]) if rec and rec.get("returns", {}).get("result") else {}
        if binding.get("askedLearner"):
            continue
        ans_ms = (ans or {}).get("returns", {}).get("consumption", {}).get("metrics", [])
        em = next((m for m in ans_ms if m["_class"] == "Core::EnergyConsumptionMetric" and not m.get("corroborates")), None)
        also = [{"id": m["id"], "scope": m.get("scope"), "source": (CM.aim(m.get("measuredBy")) or {}).get("name", m.get("measuredBy")), "name": m.get("name"), "wh": m["value"],
                 "confidence": m["confidence"], "how": m.get("source")} for m in ans_ms
                if m.get("corroborates") and m["_class"] == "Core::EnergyConsumptionMetric"]
        cm = next((m for m in ans_ms if m["_class"] == "Core::CO2EmissionMetric" and not m.get("corroborates")), None)
        ci_h = CM.find(doc, cm["usingIntensity"]) if cm else None
        p = CM.find(doc, ans["model"]) if ans else None
        dur = 0.0
        if em and em.get("startTime") and em.get("endTime"):
            dur = round((datetime.fromisoformat(em["endTime"]) - datetime.fromisoformat(em["startTime"])).total_seconds(), 2)
        mine = [v for v in viols if v["request"] == o["id"]]
        inter = {"type": "AIInteraction", "id": o["id"], "consumer": "LEARNER", "activity": atype,
                 "activityName": ACTIVITIES[atype]["name"] if atype in ACTIVITIES else atype,
                 "intent": {k: binding.get(k) for k in ("score", "margin", "method", "continued")},
                 "intentOverridden": bool(binding.get("overridden")), "model": (p or {}).get("name") or binding.get("model"),
                 "modelClass": (p or {}).get("sizeClass") or binding.get("modelClass"), "prompt": o.get("input", ""),
                 "response": (ans or {}).get("returns", {}).get("result", ""), "promptTokens": (ans or {}).get("promptTokens", 0),
                 "outputTokens": (ans or {}).get("outputTokens", 0), "durationS": dur,
                 "energyWh": em["value"] if em else 0.0, "co2g": cm["value"] if cm else 0.0,
                 "confidence": em["confidence"] if em else None, "blocked": ans is None, "time": o["issuedAt"][:19],
                 "policyActions": [{"policy": v["policyApplied"], "text": v.get("note", "")} for v in mine if v["phase"] == "before"],
                 "feedback": obs_about.get(o["id"], []), "energyMetric": em["id"] if em else None, "co2Metric": cm["id"] if cm else None,
                 "alsoMeasured": also,
                 "intensity": {"gPerKWh": ci_h["gCO2PerKWh"], "from": ci_h.get("validFrom"), "to": ci_h.get("validTo"),
                               "zone": ci_h.get("zone"), "estimated": bool(ci_h.get("estimated")), "co2Confidence": cm["confidence"],
                               "how": cm.get("source")} if ci_h else None,
                 "constraints": [{"id": v["constraint"], "text": describe_constraint(cons[v["constraint"]]) if v["constraint"] in cons else v["constraint"],
                                  "value": v.get("value"), "threshold": cons.get(v["constraint"], {}).get("threshold"),
                                  "unit": cons.get(v["constraint"], {}).get("unit", ""), "holds": False,
                                  "policy": v["policyApplied"], "scope": cons.get(v["constraint"], {}).get("scope")}
                                 for v in mine if v["phase"] == "after"]}
        if ans and atype in ACTIVITIES:
            inter["parWh"], inter["parModel"] = par_wh(atype, profiles, socratic)
            if ACTIVITIES[atype]["sufficientModelClass"] == "small" and inter["modelClass"] == "large" and inter["model"] in prof:
                inter["smallEquivalent"] = small_equivalent(prof[inter["model"]], inter["energyWh"], inter["outputTokens"])
        interactions.append(inter)
    violations = [{"id": v["constraint"], "text": describe_constraint(cons[v["constraint"]]) if v["constraint"] in cons else v["constraint"],
                   "policy": v["policyApplied"], "interaction": v["request"], "phase": v["phase"], "time": v["time"][:19],
                   **({"value": v["value"]} if "value" in v else {})} for v in viols]
    en = [m for m in metrics if m["type"] == "EnergyConsumptionMetric"]
    co = [m for m in metrics if m["type"] == "CO2EmissionMetric"]
    device = {k: v for k, v in dev.items() if not k.startswith("_")}
    device["type"] = "DeviceContext"
    return {"type": "SustainabilityProfile", "id": s["id"], "scenario": s["context"], "learner": s["actor"],
            "startedAt": s["startedAt"], "greenCompetencies": s["objectives"], "refSPDevice": device,
            "usingIntensity": grid_summary(s["zone"], sum(m["value"] for m in en if any(c["derivedFrom"] == m["id"] for c in co)),
                                           sum(m["value"] for m in co), len({c.get("usingIntensity") for c in co if c.get("usingIntensity")})),
            "interactions": interactions, "metrics": metrics, "observations": observations, "violations": violations,
            "footprints": [{"type": "SessionFootprint", "scenario": s["context"], "totalEnergyWh": sum(m["value"] for m in en),
                            "totalCO2g": sum(m["value"] for m in co), "measuredCount": sum(m["confidence"] == "MEASURED" for m in en),
                            "estimatedCount": sum(m["confidence"] == "ESTIMATED" for m in en)}]}


def record_event(sid, kind, about=None):
    """An ActivityEvent (for example the learner opening how a figure was obtained), then the rules that observe it."""
    doc = load_doc(sid)
    s = CM.session_obj(doc)
    act = CM.activity_of(doc, about) if about else (s["activities"][-1] if s["activities"] else None)
    if not act:
        return None
    if any(e["kind"] == kind and e.get("about") == about for e in act["events"]):
        return None
    ev = CM.add_event(doc, act, kind, about)
    ctx = {"event": ev, "type": CM.type_context(act["type"]), "request": None}
    for rule, text in CM.apply_rules(s["objectives"], act["type"], ctx):
        CM.observe(doc, act, rule, text, about=about, on=ev["id"])
    save_doc(doc)
    return ev


def record_agent_call(sid, model, e, purpose, type_id="assessment"):
    """A ModelCall made by an agent (not by the learner), in an activity of its own type."""
    doc = load_doc(sid)
    s = CM.session_obj(doc)
    ci = None   # priced from the zone's hourly intensity when the session is saved
    pid = CM.ensure_profile(doc, model)
    act = CM.open_activity(doc, type_id, [], CM.ms(), [("aimpro", "consumer", "AGENT")])
    rid = "ac%d" % (sum(o["id"].startswith("ac") for o in CM.all_of(doc, "Core::ModelCall")) + 1)
    call = {"_class": "Core::ModelCall", "id": rid, "issuedAt": CM.ms(), "purpose": purpose, "model": pid,
            "returns": CM.response(rid + "-T", None, CM.metrics_for(doc, rid, e, purpose, ci))}
    act["calls"].append(call)
    save_doc(doc)
    return call


def grid_summary(zone, wh=0.0, g=0.0, hours=0):
    """The grid of a session or a class for the pages: its zone and the intensity its CO2 figures used on average
    (weighted by energy); without figures yet, the zone's mean of the last days."""
    z = ZONES.get(zone, {"code": zone, "name": zone})
    if wh > 0 and g > 0:
        return {"region": zone, "name": z["name"], "gCO2PerKWh": round(g / wh * 1000, 1), "hours": hours,
                "source": "Electricity Maps: the carbon intensity of the hour of each call (%d hour%s), averaged by energy" % (hours, "" if hours == 1 else "s")}
    t = GH.typical(zone) if GH.CFG else None
    return {"region": zone, "name": z["name"], "gCO2PerKWh": t["gCO2PerKWh"] if t else None, "hours": 0,
            "source": t["source"] if t else "no value from Electricity Maps yet"}


def grid_now(zone):
    """The intensity of a zone now, from the cache (offline): the running hour, or the mean of the last days."""
    if not GH.CFG:
        return None
    hit = GH.hour_value(zone, time.time())
    if hit:
        return {"gCO2PerKWh": hit[1]["g"], "estimated": hit[1].get("estimated"), "source": "Electricity Maps, hour %s UTC" % hit[0][11:16]}
    return GH.typical(zone)


def small_equivalent(model, wh, tokens):
    """Estimated energy had a small model given an answer of the same length."""
    small = next((m for m in model_profiles() if m["sizeClass"] == "small"), None)
    if not small:
        return None
    if small["installed"] and small["baselineSource"].startswith("mean of"):
        return {"wh": tokens * small["baselineWhPerToken"], "model": small["name"], "installed": True,
                "source": "same answer length at the energy per token measured for %s on this laptop; estimate" % small["name"]}
    if not model.get("paramsB") or not small.get("paramsB"):
        return None
    return {"wh": wh * small["paramsB"] / model["paramsB"], "model": small["name"],
            "installed": small["installed"], "source": "scaled by parameter count (%s vs %s); estimate" % (
                small["parameterSize"], model["parameterSize"])}


# -------------------------------------------------------------- derived views

def story(session, scenario):
    fp = session["footprints"][0]
    ci = session["usingIntensity"]
    learner = [i for i in session["interactions"] if not i.get("blocked")]
    by_act = {}
    for m in session["metrics"]:
        if m["type"] == "EnergyConsumptionMetric" and m["consumer"] == "LEARNER":
            a = by_act.setdefault(m["activity"], {"wh": 0.0, "n": 0})
            a["wh"] += m["value"]
            a["n"] += 1
    agent_wh = sum(m["value"] for m in session["metrics"]
                   if m["type"] == "EnergyConsumptionMetric" and m["consumer"] == "AGENT")
    paras = []
    if not learner:
        return {"paragraphs": ["Nothing to tell yet. The story is written from the interactions of this session."],
                "bars": [], "byActivity": []}
    paras.append("You worked on “%s” and asked the model %d time%s, across %d activit%s. Together this drew %s, "
                 "of which %d figure%s measured on this laptop and %d estimated." % (
                     scenario["name"], len(learner), "" if len(learner) == 1 else "s", len(by_act),
                     "y" if len(by_act) == 1 else "ies", fmt_wh(fp["totalEnergyWh"]),
                     fp["measuredCount"], " was" if fp["measuredCount"] == 1 else "s were", fp["estimatedCount"]))
    top = max(by_act.items(), key=lambda kv: kv[1]["wh"])
    learner_wh = sum(a["wh"] for a in by_act.values()) or 1e-12
    paras.append("Most of it went to “%s”: %s in %d interaction%s, %d%% of your own use." % (
        ACTIVITIES[top[0]]["name"], fmt_wh(top[1]["wh"]), top[1]["n"], "" if top[1]["n"] == 1 else "s",
        round(100 * top[1]["wh"] / learner_wh)))
    # Compared with the other zones Electricity Maps values are cached for, at their mean of the last days.
    ci = session["usingIntensity"]
    others = sorted((t for t in (GH.typical(z) for z in GH.zones_cached() if z != ci["region"]) if t), key=lambda t: t["gCO2PerKWh"]) if GH.CFG else []
    others = others[:1] + others[-1:] if len(others) > 1 else others
    cmp_txt = "".join(" On the %s grid, at its average of the last %d days (%g g/kWh), the same session would be %s." % (
        ZONES.get(o["zone"], {}).get("name", o["zone"]), o["days"], o["gCO2PerKWh"], fmt_g(fp["totalEnergyWh"] / 1000 * o["gCO2PerKWh"])) for o in others)
    if ci.get("gCO2PerKWh"):
        paras.append("At the hours you worked, the %s grid averaged %g g/kWh (Electricity Maps), so this is %s.%s The energy is the same; "
                     "where and when it is drawn changes the carbon." % (ci["name"], ci["gCO2PerKWh"], fmt_g(fp["totalCO2g"]), cmp_txt))
    saved, n_small = 0.0, 0
    for i in learner:
        if ACTIVITIES[i["activity"]]["sufficientModelClass"] == "small" and i["modelClass"] == "large" and i.get("smallEquivalent"):
            saved += i["energyWh"] - i["smallEquivalent"]["wh"]
            n_small += 1
    if n_small:
        paras.append("%d of your %d interactions %s of a kind a small model usually handles. With a small model "
                     "%s would have used about %s less (estimate)." % (
                         n_small, len(learner), "was" if n_small == 1 else "were",
                         "it" if n_small == 1 else "they", fmt_wh(saved)))
    viol = [v for v in session["violations"]]
    if viol:
        paras.append("%d limit%s set by your teacher %s passed: %s." % (
            len(viol), "" if len(viol) == 1 else "s", "was" if len(viol) == 1 else "were",
            "; ".join(sorted({v["text"] for v in viol}))))
    else:
        paras.append("You stayed within all the limits set by your teacher.")
    paras.append("Recognising which activity each prompt belonged to cost %s, %.1f%% of the session." % (
        fmt_wh(agent_wh), 100 * agent_wh / (fp["totalEnergyWh"] or 1e-12)))
    paras.append("For scale: %s is a 10 W LED bulb lit for %s." % (
        fmt_wh(fp["totalEnergyWh"]), fmt_dur(fp["totalEnergyWh"] / 10 * 3600)))
    bars = [{"n": k + 1, "wh": i["energyWh"], "activity": ACTIVITIES[i["activity"]]["name"],
             "confidence": i["confidence"]} for k, i in enumerate(learner)]
    return {"paragraphs": paras, "bars": bars,
            "byActivity": [{"activity": ACTIVITIES[a]["name"], **v} for a, v in by_act.items()]}


def fmt_wh(v):
    if v < 0.001:
        return "%.2f mWh" % (v * 1000)
    return "%.0f mWh" % (v * 1000) if v < 0.1 else "%.2f Wh" % v


def fmt_g(v):
    return "%.1f mg CO2e" % (v * 1000) if v < 0.1 else "%.2f g CO2e" % v


def fmt_dur(sec):
    return "%d s" % round(sec) if sec < 90 else "%.0f min" % (sec / 60)


def class_view(scenario):
    sessions = []
    profiles = model_profiles()
    for doc in all_sessions(scenario["id"]):
        s = view_of(doc, scenario, profiles)
        if s["interactions"]:
            sessions.append(s)
    acts = {a: {"activity": ACTIVITIES[a]["name"], "learners": set(), "interactions": 0, "wh": 0.0, "g": 0.0,
                "sufficient": ACTIVITIES[a]["sufficientModelClass"], "largeUsed": 0}
            for a in scenario["activities"]}
    roles = {"LEARNER": 0.0, "AGENT": 0.0}
    comps = {c: {"id": c, "name": COMPETENCIES[c]["name"], "greenComp": COMPETENCIES[c]["greenComp"], "positive": 0, "negative": 0, "learners": set()}
             for c in scenario["greenCompetencies"]}
    cons = {c["id"]: {"text": describe_constraint(c), "policy": c["violationPolicy"], "sessions": set(), "events": 0}
            for c in scenario["constraints"]}
    measured = estimated = 0
    for s in sessions:
        for i in s["interactions"]:
            if i.get("blocked") or i["activity"] not in acts:
                continue
            a = acts[i["activity"]]
            a["learners"].add(s["id"])
            a["interactions"] += 1
            a["wh"] += i["energyWh"]
            a["g"] += i["co2g"]
            a["largeUsed"] += i["modelClass"] == "large"
        for m in s["metrics"]:
            if m["type"] == "EnergyConsumptionMetric":
                roles[m["consumer"]] = roles.get(m["consumer"], 0.0) + m["value"]
                measured += m["confidence"] == "MEASURED"
                estimated += m["confidence"] == "ESTIMATED"
        for o in s["observations"]:
            if o["competency"] in comps:
                comps[o["competency"]]["positive" if o["positive"] else "negative"] += 1
                comps[o["competency"]]["learners"].add(s["id"])
        for v in s["violations"]:
            if v["id"] in cons:
                cons[v["id"]]["sessions"].add(s["id"])
                cons[v["id"]]["events"] += 1
    for group in (acts, comps):
        for v in group.values():
            v["learners"] = len(v["learners"])
    for v in cons.values():
        v["sessions"] = len(v["sessions"])
    total_wh = sum(a["wh"] for a in acts.values()) + roles.get("AGENT", 0.0)
    # Unaggregated rows for the filters of the class page. No prompts, answers or learner names.
    rows = {"interactions": [], "metrics": [], "observations": [], "violations": []}
    for n, s in enumerate(sorted(sessions, key=lambda s: s["startedAt"]), 1):
        for i in s["interactions"]:
            rows["interactions"].append({k: i.get(k) for k in (
                "id", "time", "activity", "model", "modelClass", "energyWh", "co2g", "confidence",
                "durationS", "outputTokens", "parWh", "blocked")} | {"session": n} |
                {"also" + m["scope"].title(): m["wh"] for m in i.get("alsoMeasured", []) if m.get("scope")} |
                ({"co2Measured": i["intensity"]["co2Confidence"] == "MEASURED", "gPerKWh": i["intensity"]["gPerKWh"]} if i.get("intensity") else {}))
        rows["metrics"] += [{"session": n, "time": m.get("startTime"), "type": m["type"], "consumer": m.get("consumer"),
                             "confidence": m["confidence"], "value": m["value"]} for m in s["metrics"]]
        rows["observations"] += [{"session": n, "time": o.get("time"), "interaction": o.get("interaction"),
                                  "competency": o["competency"], "positive": o["positive"]} for o in s["observations"]]
        rows["violations"] += [{"session": n, "time": v.get("time"), "interaction": v.get("interaction"),
                                "id": v["id"], "value": v.get("value")} for v in s["violations"]]
    return {"scenario": scenario, "sessions": len(sessions), "activities": list(acts.values()), "rows": rows,
            "activityNames": {a: ACTIVITIES[a]["name"] for a in scenario["activities"]},
            "roles": roles, "competencies": list(comps.values()), "constraints": list(cons.values()),
            "totalWh": total_wh, "measured": measured, "estimated": estimated,
            "totalG": sum(s["footprints"][0]["totalCO2g"] for s in sessions),
            "intensity": grid_summary(scenario["region"], sum(s["footprints"][0]["totalEnergyWh"] for s in sessions if s["footprints"][0]["totalCO2g"]),
                                      sum(s["footprints"][0]["totalCO2g"] for s in sessions),
                                      sum(s["usingIntensity"].get("hours", 0) for s in sessions))}


def estimate(scenario):
    """Ex-ante footprint of a scenario, from activity assumptions and model baselines."""
    profiles = model_profiles()
    large = next((m for m in profiles if m["sizeClass"] == "large" and m["installed"]), None) or profiles[0]
    small = next((m for m in profiles if m["sizeClass"] == "small"), None)
    ci = grid_summary(scenario["region"])     # the zone's mean of the last days, from Electricity Maps
    g = ci.get("gCO2PerKWh")
    rows, tot, tot_sober = [], 0.0, 0.0
    for aid in scenario["activities"]:
        a = ACTIVITIES[aid]
        tokens = a["typicalInteractions"] * a["typicalOutputTokens"]
        wh = tokens * large["baselineWhPerToken"]
        use_small = small and a["sufficientModelClass"] == "small"
        sober = tokens * small["baselineWhPerToken"] if use_small else wh
        rows.append({"id": aid, "activity": a["name"], "interactions": a["typicalInteractions"], "tokens": tokens,
                     "wh": wh, "soberWh": sober, "soberModel": small["name"] if use_small else large["name"],
                     "perInteractionWh": wh / a["typicalInteractions"]})
        tot += wh
        tot_sober += sober
    outlook = []
    for c in scenario["constraints"]:
        if c["metricType"] not in METRIC_CLASS or (c["metricType"] == "CO2" and g is None):
            continue
        k = g / 1000.0 if c["metricType"] == "CO2" else 1.0
        sel = [r for r in rows if not c.get("targetActivity") or c["scope"] == "SCENARIO" or r["id"] == c["targetActivity"]]
        if c["scope"] == "SCENARIO":
            v = sum(r["wh"] for r in rows) * k
            v = v / max(1, sum(r["interactions"] for r in rows)) if c.get("aggregation") == "AVG" else v
        elif c["scope"] == "ACTIVITY":
            v = max((r["perInteractionWh"] if c.get("aggregation") == "AVG" else r["wh"]) for r in sel) * k if sel else 0
        else:
            v = max(r["perInteractionWh"] for r in sel) * k if sel else 0
        outlook.append({"id": c["id"], "text": describe_constraint(c), "expected": v, "threshold": c["threshold"],
                        "unit": c.get("unit", ""), "holds": OPS[c["operator"]](v, c["threshold"]),
                        "policy": c["violationPolicy"]})
    return {"rows": rows, "totalWh": tot, "soberWh": tot_sober, "totalG": tot / 1000 * g if g is not None else None,
            "soberG": tot_sober / 1000 * g if g is not None else None, "intensity": ci,
            "model": large["name"], "baselineSource": large["baselineSource"], "outlook": outlook}


def validate_scenario(sc):
    """Checks a scenario against the metamodel (enum literals) and the catalogue."""
    errs = []
    E = METAMODEL["enums"]
    if sc.get("tutorStyle", "socratic") not in ("socratic", "direct"):
        errs.append("Tutor style must be socratic or direct.")
    if not sc.get("name", "").strip():
        errs.append("The scenario needs a name.")
    if not sc.get("activities"):
        errs.append("Select at least one activity.")
    errs += ["Unknown activity: %s" % a for a in sc.get("activities", []) if a not in ACTIVITIES]
    errs += ["Unknown competency: %s" % c for c in sc.get("greenCompetencies", []) if c not in COMPETENCIES]
    if sc.get("region") not in ZONES:
        errs.append("Unknown grid zone %s." % sc.get("region"))
    for k, c in enumerate(sc.get("constraints", []), 1):
        for field, enum in (("metricType", "EMetricKind"), ("operator", "EConstraintOp"), ("scope", "EConstraintScope"),
                            ("violationPolicy", "EViolationPolicy"), ("role", "EConsumerKind"), ("aggregation", "EAggregation")):
            if c.get(field) not in E[enum]:
                errs.append("Constraint %d: %s must be one of %s." % (k, field, ", ".join(E[enum])))
        if not isinstance(c.get("threshold"), (int, float)):
            errs.append("Constraint %d: threshold must be a number." % k)
        if c.get("targetActivity") and c["targetActivity"] not in sc.get("activities", []):
            errs.append("Constraint %d: its target activity is not in the scenario." % k)
        if c.get("metricType") == "HARDWARE_EFFICIENCY":
            errs.append("Constraint %d: HARDWARE_EFFICIENCY is in the metamodel but not measured by this prototype." % k)
    return errs + agents.check_scenario(sc)


# ------------------------------------------------------------ game view
# Nothing here is stored. Par, scorecard and challenges are read from the same
# records as the feedback, so the game cannot disagree with the measurements.
# Par rewards a low footprint per answer, never the number of answers.

SOCRATIC_REPLY_TOKENS = 60   # the length the Socratic tutor is asked to stay under


def par_wh(activity_id, profiles=None, socratic=False):
    """Energy a typical reply for this activity needs on a model of sufficient size.

    With a Socratic tutor a reply is a short question, so par is set per reply
    at the length the tutor is asked to keep, not at the length of a full answer.
    """
    a = ACTIVITIES[activity_id]
    profiles = profiles or model_profiles()
    m = next((x for x in profiles if x["sizeClass"] == a["sufficientModelClass"]), None) or profiles[0]
    tokens = SOCRATIC_REPLY_TOKENS if socratic else a["typicalOutputTokens"]
    return tokens * m["baselineWhPerToken"], m["name"]


def game(session, scenario):
    profiles = model_profiles()
    soc = scenario.get("tutorStyle", "socratic") == "socratic"
    card = []
    for i in session["interactions"]:
        if i.get("blocked"):
            continue
        par = i.get("parWh") or par_wh(i["activity"], profiles, soc)[0]
        ratio = i["energyWh"] / par if par else 1.0
        card.append({
            "id": i["id"], "n": len(card) + 1, "activity": i["activityName"], "parWh": par,
            "parModel": i.get("parModel") or par_wh(i["activity"], profiles, soc)[1],
            "wh": i["energyWh"], "diff": i["energyWh"] - par,
            "result": "under" if ratio <= 0.9 else "on" if ratio <= 1.1 else "over",
            "rightSize": i["modelClass"] == "small" or ACTIVITIES[i["activity"]]["sufficientModelClass"] == "large",
            "repeat": any(f["text"].startswith("This prompt is very close") for f in i.get("feedback", []))})
    streak = best = 0
    for c in card:
        streak = streak + 1 if c["result"] != "over" else 0
        best = max(best, streak)
    fresh = 0
    for c in card:
        fresh = 0 if c["repeat"] else fresh + 1
    comp = session["greenCompetencies"]
    ch = []
    if "G03" in comp:
        ch.append({"competency": "G03", "name": "Right size", "goal": "Three answers from a model no larger than the activity needs",
                   "have": sum(c["rightSize"] for c in card), "need": 3})
    if "G23" in comp:
        ch.append({"competency": "G23", "name": "Three at par", "goal": "Three answers in a row at or under par",
                   "have": best, "need": 3})
        ch.append({"competency": "G23", "name": "No second asking", "goal": "Five prompts in a row without repeating one",
                   "have": fresh, "need": 5})
    if "G06" in comp:
        ch.append({"competency": "G06", "name": "Check the figures", "goal": "Open how a figure was obtained",
                   "have": int(any(o["competency"] == "G06" for o in session["observations"])), "need": 1})
    for c in ch:
        c["have"] = min(c["have"], c["need"])
        c["done"] = c["have"] >= c["need"]
    others = []
    for doc in all_sessions(scenario["id"]):
        if CM.session_obj(doc)["id"] == session["id"]:
            continue
        o = view_of(doc, scenario, profiles)
        vals = [i["energyWh"] for i in o["interactions"] if not i.get("blocked")]
        if vals:
            others.append(statistics.mean(vals))
    mine = statistics.mean([c["wh"] for c in card]) if card else None
    return {"card": card, "parTotal": sum(c["parWh"] for c in card), "whTotal": sum(c["wh"] for c in card),
            "streak": streak, "bestStreak": best, "challenges": ch,
            "classMedianWh": statistics.median(others) if others else None, "classSessions": len(others),
            "meanWh": mine}


# ------------------------------------------------------------ interaction

DEGRADE_TOKENS = 120
TIE_MARGIN = 0.03     # below this similarity gap the learner is asked which activity it is
# A prompt that opens with a question word or a command verb is a new request, even without a question mark.
REQUEST_OPENERS = set("""what why how when where which who whom whose can could would should is are was were does do did will
encrypt decrypt write explain show give design draw create make build generate list find fix debug normalise normalize select
sort solve compare describe define check translate convert implement refactor review test summarise summarize calculate
compute help tell plan analyse analyze configure install""".split())


def new_request(prompt):
    words = re.findall(r"[a-z]+", prompt.lower())
    return bool(words) and (words[0] in REQUEST_OPENERS or words[0] in ("please", "now") and len(words) > 1 and words[1] in REQUEST_OPENERS)


def interact(body, emit):
    """One learner question, recorded as a Core::Workflow of two ModelCalls: activity recognition, then the answer.
    Each returns its result and its consumption; the workflow's consumption is composed by its CompositionRules."""
    sid = body["sessionId"]
    doc = load_doc(sid)
    so = CM.session_obj(doc)
    scenario = load(scenario_path(so["context"]))
    ci = None   # calls are priced from the zone's hourly intensity when the session is saved
    all_profiles = model_profiles()
    session = view_of(doc, scenario, all_profiles)
    prompt = body["prompt"].strip()
    profiles = {m["name"]: m for m in all_profiles if m["installed"]}
    model = profiles.get(body.get("model")) or next(iter(profiles.values()))
    iid = "i%d" % (len(CM.all_of(doc, "Core::Workflow")) + 1)
    rules = [r["id"] for r in CM.of_class("CompositionRule")]

    # 1. the intent agent binds the prompt to an ActivityType of the scenario (a ModelCall to the embedding model)
    with GEN_LOCK:
        run = METER.start()
        try:
            b = AGENT.bind(prompt, scenario["activities"])
        finally:
            agent_e = METER.stop(run)
    prev = next((x for x in reversed(session["interactions"]) if not x.get("blocked")), None)
    answering = prev and prev["response"].rstrip().endswith("?") and "?" not in prompt
    if answering and new_request(prompt):
        # The tutor's last message ended with a question, but "Encrypt the word ATTACK..." or "Write tests for..."
        # is a new request, not an answer to it.
        answering = False
    if prev and not body.get("activity") and (answering or b["score"] < 0.56) and prev["activity"] in scenario["activities"]:
        b.update({"activity": prev["activity"], "continued": True,
                  "method": "continues the previous exchange (%s)" % (
                      "a reply to the tutor's question" if answering else "no activity matched closely")})
    activity = body.get("activity") or b["activity"]
    tie = not body.get("activity") and not b.get("continued") and b.get("second") and b["margin"] < TIE_MARGIN
    binding = {"activity": activity, "score": b["score"], "margin": b["margin"], "method": b["method"],
               "continued": b.get("continued"), "overridden": bool(body.get("activity"))}
    if tie:
        binding.update(askedLearner=True, options=[b["activity"], b["second"]])
    emb = CM.ensure_profile(doc, {"name": EMBED_MODEL if AGENT.ok else "keyword-overlap", "sizeClass": "embedding", "inferenceMode": "SINGLE"})
    rec = {"_class": "Core::ModelCall", "id": iid + ".r", "issuedAt": CM.ms(), "purpose": "activity recognition",
           "model": emb, "returns": CM.response(iid + ".r-T", json.dumps(binding), CM.metrics_for(doc, iid + ".r", agent_e, "Intent agent", ci))}
    wf = {"_class": "Core::Workflow", "id": iid, "issuedAt": rec["issuedAt"], "input": prompt, "mode": "SEQUENTIAL", "steps": [rec], "rules": rules}
    act = CM.open_activity(doc, activity, [c["id"] for c in scenario["constraints"]], rec["issuedAt"])
    act["calls"].append(wf)

    def finish():
        wf["returns"] = {"_class": "Core::Response", "consumption": CM.compose(doc, iid, wf["steps"], rules, ci)}
        ans = next((st for st in wf["steps"] if st.get("purpose") == "answer"), None)
        if ans and ans.get("returns", {}).get("result") is not None:
            wf["returns"]["result"] = ans["returns"]["result"]
        save_doc(doc)

    if tie:
        # Two activities are nearly tied: ask the learner instead of guessing. Nothing is generated and
        # no evidence is recorded, so a wrong guess cannot turn into a competency observation.
        finish()
        emit({"type": "choose", "options": [{"id": a, "name": ACTIVITIES[a]["name"]} for a in (b["activity"], b["second"])],
              "score": b["score"], "margin": b["margin"]})
        return
    emit({"type": "intent", "activity": activity, "activityName": ACTIVITIES[activity]["name"],
          "score": b["score"], "method": b["method"]})

    # 2. constraints are checked before spending anything
    session = view_of(doc, scenario, all_profiles)
    actions, blocked, cap = [], False, None
    for st in check_constraints(session, scenario, activity, iid):
        c = next(x for x in scenario["constraints"] if x["id"] == st["id"])
        exceeded = not st["holds"]
        if c["scope"] == "INTERACTION":
            predicted = model["baselineWhPerToken"] * ACTIVITIES[activity]["typicalOutputTokens"]
            if c["metricType"] == "CO2":
                now_g = grid_now(so["zone"])
                predicted = predicted / 1000 * now_g["gCO2PerKWh"] if now_g else 0.0
            exceeded = not OPS[c["operator"]](predicted, c["threshold"])
        if not exceeded or c["violationPolicy"] == "WARN":
            continue
        policy = c["violationPolicy"]
        if policy == "SUBSTITUTE":
            small = next((m for m in profiles.values() if m["sizeClass"] == "small"), None)
            if small and small["name"] != model["name"]:
                actions.append({"policy": "SUBSTITUTE", "text": "Limit reached (%s). Answering with %s instead of %s."
                                % (st["text"], small["name"], model["name"])})
                model = small
            else:
                policy = "DEGRADE"
                actions.append({"policy": "SUBSTITUTE", "text": "Limit reached (%s). No smaller model is installed, "
                                "so the answer is shortened instead." % st["text"]})
                cap = DEGRADE_TOKENS
        elif policy == "DEGRADE":
            cap = DEGRADE_TOKENS
            actions.append({"policy": "DEGRADE", "text": "Limit reached (%s). The answer is kept short." % st["text"]})
        elif policy == "BLOCK":
            blocked = True
            actions.append({"policy": "BLOCK", "text": "Limit reached (%s). The model is not called." % st["text"]})
        CM.violation(doc, c["id"], iid, "before", actions[-1]["policy"], note=actions[-1]["text"])
    if actions:
        emit({"type": "policy", "actions": actions})

    if blocked:
        finish()
        session = view_of(doc, scenario, all_profiles)
        emit({"type": "done", "interaction": session["interactions"][-1], "session": public(session, scenario)})
        return

    # 3. generation, with the power of the laptop sampled while it runs
    socratic = scenario.get("tutorStyle", "socratic") == "socratic"
    if socratic:
        system = ("You are a Socratic tutor in a computer science course. Do not give the solution, the corrected code "
                  "or the full explanation. Reply with one short guiding question, or a hint followed by a question, "
                  "that leads the student to the next step of their own reasoning. When the student answers, say in a "
                  "few words whether they are right, then ask the next question. Once the student has reached the "
                  "answer, confirm it in one sentence and stop. Give the answer directly only if the student says "
                  "they give up. Keep every reply under 60 words.")
    else:
        system = ("You are a tutor in a computer science course. Answer the student's question directly and concisely. "
                  "Use short code examples when they help.")
    if cap:
        system += " Answer in at most three sentences."
    msgs = [{"role": "system", "content": system}]
    for p_ in session["interactions"][-8:]:
        if not p_.get("blocked"):
            msgs += [{"role": "user", "content": p_["prompt"]}, {"role": "assistant", "content": p_["response"]}]
    msgs.append({"role": "user", "content": prompt})
    payload = {"model": model["name"], "messages": msgs, "stream": True, "options": {"num_predict": cap or (220 if socratic else 700)}}
    if model.get("thinking"):
        payload["think"] = False
    final, text = {}, []
    with GEN_LOCK:
        run = METER.start()
        try:
            req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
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
            e = METER.stop(run)

    # 4. the runtime model is filled: the answer step returns its result and its consumption
    pid = CM.ensure_profile(doc, model)
    ans = {"_class": "Core::ModelCall", "id": iid + ".a", "issuedAt": CM.ms(), "purpose": "answer", "model": pid,
           "promptTokens": final.get("prompt_eval_count", 0), "outputTokens": final.get("eval_count", 0),
           "returns": CM.response(iid + ".a-T", "".join(text), CM.metrics_for(doc, iid + ".a", e, "Interaction %s" % iid, ci))}
    wf["steps"].append(ans)
    finish()
    load_s = final.get("load_duration", 0) / 1e9
    if e["confidence"] == "MEASURED" and ans["outputTokens"] >= 20 and load_s < 1:
        learn_baseline(model["name"], e["wh"], ans["outputTokens"])

    # 5. observation rules of the model are evaluated on the request
    rep = AGENT.repeated(sid, b["vector"])
    eq = small_equivalent(model, e["wh"], ans["outputTokens"]) if model["sizeClass"] == "large" else None
    ctx = {"request": {"id": iid, "outputTokens": ans["outputTokens"], "promptTokens": ans["promptTokens"]},
           "model": {"name": model["name"], "sizeClass": model["sizeClass"], "parameterSize": model.get("parameterSize")},
           "type": CM.type_context(activity), "event": None,
           "similarity": rep[0] if rep else 0.0, "similar_to": rep[1] if rep else None, "energy": fmt_wh(e["wh"]),
           "small_equivalent": (" %s would have used about %s (%s)." % (eq["model"] if eq["installed"] else "A small model",
                                                                         fmt_wh(eq["wh"]), eq["source"])) if eq else ""}
    for rule, txt in CM.apply_rules(so["objectives"], activity, ctx):
        CM.observe(doc, act, rule, txt, about=iid)
    AGENT.remember(sid, iid, b["vector"])

    # 6. constraints after the answer
    session = view_of(doc, scenario, all_profiles)
    for st in check_constraints(session, scenario, activity, iid):
        if not st["holds"]:
            CM.violation(doc, st["id"], iid, "after", st["policy"], value=st["value"])
    save_doc(doc)
    session = view_of(doc, scenario, all_profiles)
    emit({"type": "done", "interaction": session["interactions"][-1], "session": public(session, scenario)})


def public(session, scenario):
    """Session model plus the derived values the learner view needs."""
    last_act = session["interactions"][-1]["activity"] if session["interactions"] else scenario["activities"][0]
    last_id = session["interactions"][-1]["id"] if session["interactions"] else None
    per_act = {}
    for i in session["interactions"]:
        if not i.get("blocked"):
            p = per_act.setdefault(i["activity"], {"n": 0, "wh": 0.0})
            p["n"] += 1
            p["wh"] += i["energyWh"]
    comp = []
    for c in session["greenCompetencies"]:
        obs = [o for o in session["observations"] if o["competency"] == c]
        comp.append(dict(COMPETENCIES[c], positive=sum(o["positive"] for o in obs),
                         negative=sum(not o["positive"] for o in obs)))
    return dict(session, derived={
        "constraints": check_constraints(session, scenario, last_act, last_id),
        "perActivity": per_act, "competencies": comp, "game": game(session, scenario),
        "agentWh": sum(m["value"] for m in session["metrics"]
                       if m["type"] == "EnergyConsumptionMetric" and m["consumer"] == "AGENT")})


# ------------------------------------------------------------------ HTTP

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if any(k in str(args[0] if args else "") for k in ("/api/", "/gateway/")):
            sys.stderr.write("%s %s\n" % (now(), args[0]))

    def send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if (path.startswith("/alm/") or path.startswith("/api/alm/")) and self.client_address[0] not in gateway.LOOPBACK:
                return self.send_json({"error": "local callers only"}, 403)
            if path == "/alm/v1/models":
                names = [p["name"] for p in model_profiles() if p.get("installed")] + [o["id"] for o in alm_gateway.DOM.of_class("AIModelProfile")]
                return self.send_json({"object": "list", "data": [{"id": n, "object": "model", "owned_by": "aimpro"} for n in names]})
            if path == "/api/alm/runs":
                q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                return self.send_json(alm_report.runs(q.get("context")))
            m = re.match(r"/api/alm/runs/([\w.:-]+)$", path)
            if m:
                try:
                    return self.send_json(alm_report.run_report(m.group(1)))
                except KeyError as e:
                    return self.send_json({"error": str(e.args[0])}, 404)
            if path == "/api/meta":
                return self.send_json({
                    "metamodel": METAMODEL, "catalogue": CATALOGUE, "models": model_profiles(),
                    "power": {"available": METER.available, "idleW": METER.idle_w()}, "secondSource": XM.status(), "hourlyGrid": GH.status(),
                    "intent": {"method": "embedding similarity (%s)" % EMBED_MODEL if AGENT.ok else "keyword overlap"},
                    "certification": agents.certification(), "aim": agents.aim(),
                    "jjodel": {k: agents.K.MMS[k] for k in ("Certification Design", "aIm", "Attempt")},
                    "core": {"Core": agents.K.MMS["Core"]}, "aimproModel": CM.AIM})
            if path == "/api/attempts":
                q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                return self.send_json(agents.attempts(q.get("scenario"), q.get("learner")))
            m = re.match(r"/api/attempts/([\w-]+)$", path)
            if m:
                return self.send_json(agents.load_attempt(m.group(1)))
            if path == "/gateway/status":
                return self.send_json(dict(gateway.status(), examples=gateway.examples()))
            if path == "/api/coding/sessions":
                return self.send_json(gateway.sessions())
            m = re.match(r"/api/coding/sessions/([\w-]+)$", path)
            if m:
                return self.send_json(gateway.session(m.group(1)))
            if path == "/api/designs":
                return self.send_json(designer.listing())
            m = re.match(r"/api/designs/([\w-]+)$", path)
            if m:
                return self.send_json(designer.get(m.group(1)))
            if path == "/api/learners":
                return self.send_json(agents.learners())
            m = re.match(r"/api/learners/([^/?]+)$", path)
            if m:
                return self.send_json(agents.learner_record(urllib.parse.unquote(m.group(1))))
            if path == "/api/achievements":
                q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                return self.send_json(agents.achievements(q.get("learner")))
            if path == "/api/scenarios":
                d = os.path.join(DATA, "scenarios")
                return self.send_json([load(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".json")])
            m = re.match(r"/api/sessions/([\w-]+)(/story|/model)?$", path)
            if m and m.group(1).startswith("al") and m.group(2) == "/model":
                doc = alm_gateway.load(m.group(1))
                return self.send_json({"doc": doc, "conformance": alm_gateway.validate(doc)})
            if m:
                doc = load_doc(m.group(1))
                sc = load(scenario_path(CM.session_obj(doc)["context"]))
                if m.group(2) == "/model":
                    return self.send_json({"doc": doc, "conformance": CM.validate(doc, sc)})
                s = view_of(doc, sc)
                if m.group(2):
                    if s["interactions"] and record_event(s["id"], "footprint-account-read"):
                        s = load_session(s["id"], sc)
                    return self.send_json(story(s, sc))
                return self.send_json({"session": public(s, sc), "scenario": sc})
            m = re.match(r"/api/class/([\w-]+)$", path)
            if m:
                return self.send_json(class_view(load(scenario_path(m.group(1)))))
            return self.static(path)
        except FileNotFoundError:
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            body = self.body()
            if path.startswith("/alm/") or path.startswith("/api/alm/"):
                if self.client_address[0] not in gateway.LOOPBACK:
                    return self.send_json({"error": "local callers only"}, 403)
            if path == "/alm/v1/chat/completions":
                try:
                    return self.send_json(alm_gateway.chat_completion(body, self.headers))
                except alm_gateway.Refused as r:
                    return self.send_json({"error": {"message": str(r), "type": "aimpro_gateway", "code": r.code}}, r.status)
            if path == "/api/alm/events":
                try:
                    return self.send_json(alm_events.receive(body))
                except ValueError as e:
                    return self.send_json({"error": str(e)}, 400)
            if path == "/api/estimate":
                errs = validate_scenario(body)
                return self.send_json({"errors": errs} if errs else estimate(body))
            if path == "/api/scenarios":
                errs = validate_scenario(body)
                if errs:
                    return self.send_json({"errors": errs}, 400)
                body["id"] = body.get("id") or (re.sub(r"[^a-z0-9]+", "_", body["name"].lower()).strip("_")[:40] or "scenario")
                for k, c in enumerate(body["constraints"], 1):
                    c["id"] = "c%d" % k
                save(scenario_path(body["id"]), body)
                designer.decided(body)
                return self.send_json(body)
            if path == "/api/sessions":
                sc = load(scenario_path(body["scenarioId"]))
                return self.send_json({"session": public(new_session(sc, body.get("learner")), sc), "scenario": sc})
            if path == "/api/evidence":
                record_event(body["sessionId"], "provenance-opened", body.get("interaction"))
                s = load_session(body["sessionId"])
                return self.send_json({"session": public(s, load(scenario_path(s["scenario"])))})
            if path.startswith("/gateway/"):
                g = path[len("/gateway/"):]
                try:
                    if g == "session":
                        return self.send_json(gateway.new_session(body.get("developer"), body.get("workspace"), body.get("region") or "FR"))
                    if g == "workflow/start":
                        return self.send_json(gateway.start_workflow(body["session"], body["activityType"], body.get("command", body["activityType"]),
                                                                     body.get("input", ""), body.get("file"), body.get("language")))
                    if g == "chat":
                        return self.send_json(gateway.model_call(body["session"], body["workflow"], body.get("purpose", "model call"), body["model"],
                                                                 body["messages"], body.get("maxTokens", 400), body.get("parent")))
                    if g == "tool":
                        return self.send_json(gateway.tool_call(body["session"], body["workflow"], body["tool"], body.get("durationMs", 0),
                                                                body.get("input", ""), body.get("result", ""), body.get("parent")))
                    if g == "event":
                        return self.send_json(gateway.record_event(body["session"], body["workflow"], body["kind"]))
                    if g == "chat-turn":
                        gateway._require_local(body["model"])   # refuse before the stream starts
                        self.send_response(200)
                        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Connection", "close")
                        self.end_headers()

                        def emit(obj):
                            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                            self.wfile.flush()
                        try:
                            gateway.chat_turn(body["session"], body.get("prompt"), body["model"], body.get("editor"), body.get("tools"), emit)
                        except Exception as e:
                            emit({"type": "error", "error": str(e)})
                        return
                    if g == "workflow/end":
                        return self.send_json(gateway.end_workflow(body["session"], body["workflow"], body.get("result", "")))
                except KeyError as e:
                    return self.send_json({"error": str(e)}, 400)
            if path == "/api/assess":
                r = agents.assess(body["sessionId"], body.get("reflection", ""))
                return self.send_json(r, 400 if "error" in r else 200)
            m = re.match(r"/api/attempts/([\w-]+)/decision$", path)
            if m:
                r = agents.decide(m.group(1), body.get("decision"), body.get("educator"), body.get("finals"), body.get("reason"))
                return self.send_json(r, 400 if "error" in r else 200)
            if path in ("/api/interact", "/api/design"):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(obj):
                    self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                    self.wfile.flush()
                try:
                    (interact if path == "/api/interact" else designer.design)(body, emit)
                except Exception as e:
                    emit({"type": "error", "error": str(e)})
                return
            self.send_json({"error": "not found"}, 404)
        except FileNotFoundError:
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def static(self, path):
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        full = os.path.normpath(os.path.join(STATIC, rel))
        if not full.startswith(STATIC) or not os.path.isfile(full):
            return self.send_json({"error": "not found"}, 404)
        ctype = {"html": "text/html", "css": "text/css", "js": "text/javascript"}.get(full.rsplit(".", 1)[-1], "text/plain")
        with open(full, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


import agents  # noqa: E402  (the agents read the definitions above through this module)
agents.ctx = sys.modules[__name__]
import gateway  # noqa: E402  (second domain: the coding agent in VS Code)
gateway.ctx = sys.modules[__name__]
import designer  # noqa: E402  (the tutor's agentic workflow)
designer.ctx = sys.modules[__name__]
import alm_gateway  # noqa: E402  (third domain: the agents of the AIM-PRO ALM prototype)
alm_gateway.ctx = sys.modules[__name__]
import alm_events  # noqa: E402
import alm_report  # noqa: E402


if __name__ == "__main__":
    print("AIM-PRO sustainability prototype on http://127.0.0.1:%d" % PORT)
    XM.configure(load, save)
    os.makedirs(alm_gateway.DIR, exist_ok=True)
    records = [(os.path.join(DATA, "sessions"), "aimpro"), (designer.DIR, "aimpro"), (gateway.DIR, "coding"), (alm_gateway.DIR, "alm")]
    XM.scan(records)
    GH.configure(XM, records)
    XM.PRICE = lambda d: GH.price(d)
    print("hourly grid intensity: %s" % ("Electricity Maps, token from %s" % GH.CFG["tokenFile"] if GH.TOKEN else GH.REASON))
    print("second energy source: %s" % ("%s, through the store at %s" % (XM.CFG["label"], XM.STORE.url) if XM.STORE else XM.REASON))
    print("power telemetry: %s; intent agent: %s" % ("available" if METER.available else "unavailable (estimates only)",
                                                     "embeddings" if AGENT.ok else "keywords"))
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
