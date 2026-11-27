"""Assessment agent and certification step, writing only objects of the AIM Pro metamodels.

Definitions read (never changed):
  models/certification.json  Certification Design: Domain, CompetencyCluster, Prerequisite, AssessmentBlueprint
  models/aim_model.json      aIm: LearningOutcome, OutcomeGroup, Prerequisite, RuleDefinition, Rubric,
                             ActivityDefinition, AssessmentSpecification, AgentSpecialization, PolicySet, DomainModel
Records written (checked against models/jjodel_snapshot.txt before saving):
  aIm: ExecutionContext, Participant, ActivityOccurrence, LearningEvidence, WorkerTask, TaskResult, Evaluation,
       HumanDecision, LearningState, StateChange, TaskPlan (with Findings)
  Attempt: AssessmentAttempt, ActivityAttempt

The assessment agent is an aIm AgentSpecialization (EVALUATOR). It derives judgments from the session rules
and uses a small local model only to propose rubric levels on the reflection. aIm has no certifying worker
category, so certification is not an agent run: after an ASSESSOR's HumanDecision, fixed rules update the
learner's LearningStates and record a StateChange when an OutcomeGroup (the runtime form of a CompetencyCluster)
is satisfied. The project has no class for an issued badge or certificate (D2.1, Section 13.3), so none is written.
"""
import copy
import json
import os
import re
import uuid
from datetime import datetime, timedelta

import conformance as K

ctx = None   # the server module, set by server.py

ROOT = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(ROOT, "data", "records")
CONTEXTS = os.path.join(RECORDS, "contexts")
os.makedirs(CONTEXTS, exist_ok=True)
MM_VERSION = "AIM Pro Rev 30.8"
EVIDENCE_KIND = {"OBJECTIVE_ITEM_RESPONSE": "OBJECTIVE_RESPONSE", "SCENARIO_CASE_ITEM": "CASE_RESULT",
                 "RUBRIC_MICROTASK": "CRITERIA_BASED_PRODUCT", "TOOL_TRACE": "TOOL_TRACE", "REFLECTIVE_LOG": "REFLECTIVE_RECORD",
                 "PEER_TEACHER_REVIEW": "PEER_REVIEW", "IDENTITY_INTEGRITY_CHECK": "INTEGRITY_CHECK"}


# ------------------------------------------------------------------ definitions (read only)

def _objects(name):
    with open(os.path.join(ROOT, "models", name), encoding="utf-8") as f:
        return json.load(f)


def certification():
    return _objects("certification.json")


def aim():
    return _objects("aim_model.json")


def _flat(objs):
    out = []
    for o in objs:
        out.append(o)
        for v in o.values():
            for x in v if isinstance(v, list) else [v]:
                if isinstance(x, dict) and "_class" in x:
                    out += _flat([x])
    return out


def cert_obj(name):
    return next((o for o in _flat(certification()["objects"]) if o.get("name") == name), None)


def aim_obj(oid):
    return next((o for o in aim()["objects"] if o.get("id") == oid), None)


def _source(o, cls):
    """The Certification Design object named in an aIm object's provenance, e.g. 'Certification Design::AssessmentBlueprint BP-SUS-1 v0.1'."""
    for s in o["provenance"].get("sources", []):
        m = re.match(r"Certification Design::%s (\S+)" % cls, s)
        if m:
            return cert_obj(m.group(1))
    return None


def group_for(cluster_name):
    return next((o for o in aim()["objects"] if o["_class"] == "aIm::OutcomeGroup"
                 and any(s.startswith("Certification Design::CompetencyCluster %s " % cluster_name) for s in o["provenance"]["sources"])), None)


def comp_of(outcome_id):
    return outcome_id[3:] if outcome_id.startswith("LO-") else outcome_id


def rules(text):
    out = {}
    for part in (text or "").split(";"):
        if "=" in part:
            k, v = (x.strip() for x in part.split("=", 1))
            if re.fullmatch(r"-?\d+(\.\d+)?", v):
                v = float(v) if "." in v else int(v)
            elif v.lower() in ("yes", "no"):
                v = v.lower() == "yes"
            out[k] = v
    return out


def spec_of(sc):
    ids = sc.get("assessmentSpecs") or []
    return aim_obj(ids[0]) if ids else None


def check_scenario(sc):
    """Consistency between a scenario, its AssessmentSpecification and the blueprint and clusters behind it."""
    if not sc.get("assessmentSpecs"):
        return []
    errs = []
    for sid in sc["assessmentSpecs"]:
        spec = aim_obj(sid)
        if not spec or spec["_class"] != "aIm::AssessmentSpecification":
            errs.append("Assessment: unknown AssessmentSpecification %s." % sid)
            continue
        bp = _source(spec, "AssessmentBlueprint")
        if not bp:
            errs.append("Assessment: %s names no AssessmentBlueprint in its provenance." % sid)
            continue
        if bp["status"] != "Active":
            errs.append("Assessment: blueprint %s is %s, not Active." % (bp["name"], bp["status"]))
        for cname in bp["clusterReference"]:
            cl = cert_obj(cname)
            missing = [c for c in cl["mandatoryCompetencies"] if c not in sc.get("greenCompetencies", [])]
            if missing:
                errs.append("Assessment: cluster %s needs %s among the scenario's competencies." % (cname, ", ".join(missing)))
            absent = [c for c in cl["mandatoryCompetencies"] if "LO-" + c not in spec["outcomes"]]
            if absent:
                errs.append("Assessment: %s does not assess %s, required by cluster %s." % (sid, ", ".join(absent), cname))
    return errs


# ------------------------------------------------------------------ records

def _prov(origin, responsible, sources=None, rationale=None):
    p = {"_class": "aIm::Provenance", "origin": origin, "sources": sources or [], "responsible": responsible}
    if rationale:
        p["rationale"] = rationale
    return p


def _ent(cls, oid, prov, **f):
    return dict({"_class": "aIm::" + cls, "id": oid, "version": "1", "provenance": prov}, **f)


def _ref(t, oid, version="1"):
    return {"_class": "aIm::EntityRef", "type": t, "id": oid, "version": version}


def _key(s):
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")


def _ctx_path(scenario_id):
    return os.path.join(CONTEXTS, scenario_id + ".json")


def load_context(sc):
    p = _ctx_path(sc["id"])
    if os.path.exists(p):
        return ctx.load(p)
    c = _ent("ExecutionContext", "CTX-" + sc["id"], _prov("INITIAL_CONTEXT", "AIM-PRO prototype", ["scenario " + sc["id"]]),
             metamodelVersion=MM_VERSION, mode="LEARNING", status="ACTIVE", models=["DM-GREEN-AI"], participants=[],
             policies="PS-ASSESS", learningStates=[], activityOccurrences=[])
    return {"_scenario": sc["id"], "objects": [c]}


def _context_obj(doc):
    return doc["objects"][0]


def participant(doc, subject, role):
    pid = "P-" + _key(subject)
    p = next((o for o in doc["objects"] if o.get("id") == pid), None)
    if not p:
        p = _ent("Participant", pid, _prov("OBSERVED_EVENT", "AIM-PRO prototype", ["pseudonym entered in the prototype"]),
                 subjectKey=subject, roles=[role])
        doc["objects"].append(p)
        _context_obj(doc)["participants"].append(pid)
    elif role not in p["roles"]:
        p["roles"].append(role)
    return p


def _index(*docs):
    defs = certification()["objects"] + aim()["objects"]
    for f in os.listdir(RECORDS):   # the shared context refers to objects kept in earlier attempt records
        if f.endswith(".json"):
            defs += ctx.load(os.path.join(RECORDS, f))["objects"]
    extra = {c["id"]: "Competency::Competency" for c in ctx.CATALOGUE["competencies"]}
    return K.index_of(defs + [o for d in docs for o in d["objects"]], extra)


def validate(*docs):
    idx = _index(*docs)
    return [e for d in docs for o in d["objects"] for e in K.check(o, None, idx)]


def _save(doc, ctxdoc):
    doc["_meta"]["conformance"] = validate(doc, ctxdoc)
    ctx.save(os.path.join(RECORDS, doc["_meta"]["attemptKey"] + ".json"), doc)
    ctx.save(_ctx_path(ctxdoc["_scenario"]), ctxdoc)
    return doc


def load_attempt(key):
    return ctx.load(os.path.join(RECORDS, key + ".json"))


def attempts(scenario=None, learner=None):
    out = []
    for f in sorted(os.listdir(RECORDS)):
        if f.endswith(".json"):
            a = ctx.load(os.path.join(RECORDS, f))
            m = a["_meta"]
            if (not scenario or m["scenario"] == scenario) and (not learner or m["learner"] == learner):
                out.append(a)
    return sorted(out, key=lambda a: a["_meta"]["submittedAt"], reverse=True)


def achievements(learner=None):
    """StateChanges that record a satisfied OutcomeGroup."""
    out = []
    for a in attempts(learner=learner):
        for o in a["objects"]:
            if o["_class"] == "aIm::StateChange" and o["change"].startswith("OutcomeGroup "):
                out.append(dict(o, _learner=a["_meta"]["learner"], _scenario=a["_meta"]["scenarioName"], _attempt=a["_meta"]["attemptKey"]))
    return out


def learners():
    """Every learner with a session or an attempt."""
    names = {ctx.CM.session_obj(d)["actor"] for d in ctx.all_sessions()}
    names |= {a["_meta"]["learner"] for a in attempts()}
    return sorted(n for n in names if n)


STATE_RE = re.compile(r"LearningState LS-(.+)-(LO-\S+): (\w+)/(\w+) to (\w+)/(\w+)")


def learner_record(learner):
    """What a learner has achieved, read only from the stored records: the StateChanges written by the certification step
    (cluster achievements and verified learning states), the attempts and their decisions, and the sessions behind them."""
    atts = attempts(learner=learner)
    names, states, achieved = {}, {}, {}
    for a in reversed(atts):  # oldest first, so later changes win
        m = a["_meta"]
        for r in m.get("results", []):
            names[r["competency"]] = r["name"]
        for o in a["objects"]:
            if o["_class"] != "aIm::StateChange":
                continue
            x = STATE_RE.match(o["change"])
            if x and x.group(1) == learner:
                states[x.group(2)] = {"outcome": x.group(2), "competency": comp_of(x.group(2)), "acquisition": x.group(5),
                                      "verification": x.group(6), "recordedAt": o["recordedAt"], "attempt": m["attemptKey"],
                                      "scenario": m["scenarioName"], "decidedBy": m.get("decidedBy"), "stateChange": o["id"]}
            y = re.search(r"CompetencyCluster (\S+) v([\d.]+)", o["change"])
            if o["change"].startswith("OutcomeGroup ") and y:
                achieved[y.group(1)] = {"version": y.group(2), "recordedAt": o["recordedAt"], "attempt": m["attemptKey"],
                                        "scenario": m["scenarioName"], "session": m.get("session"), "decidedBy": m.get("decidedBy"),
                                        "stateChange": o["id"], "basis": o.get("authorizationBasis")}
    # Which scenarios assess which cluster, through their AssessmentSpecification and its blueprint.
    assessed_in = {}
    sdir = os.path.join(ctx.DATA, "scenarios")
    for f in sorted(os.listdir(sdir)):
        if f.endswith(".json"):
            sc = ctx.load(os.path.join(sdir, f))
            spec = spec_of(sc)
            bp = spec and _source(spec, "AssessmentBlueprint")
            for c in (bp or {}).get("clusterReference", []):
                assessed_in.setdefault(c, []).append({"id": sc["id"], "name": sc["name"]})
    clusters = []
    for c in _flat(certification()["objects"]):
        if c.get("_class") != "Certification Design::CompetencyCluster":
            continue
        comp = lambda g, req: dict({"competency": g, "name": names.get(g, ""), "required": req},
                                   **(states.get("LO-" + g) or {"acquisition": "NOT_OBSERVED", "verification": "UNVERIFIED"}))
        prereq = [{"name": p["name"], "type": p.get("type"), "target": p.get("target"),
                   "met": p.get("target") in achieved} for p in c.get("prerequisites", [])]
        clusters.append({"name": c["name"], "title": c["title"], "description": c.get("description"), "version": c.get("version"),
                         "proficiency": c.get("proficiency"), "status": c.get("status"), "achieved": achieved.get(c["name"]),
                         "competencies": [comp(g, True) for g in c.get("mandatoryCompetencies", [])]
                                         + [comp(g, False) for g in c.get("optionalCompetencies", [])],
                         "prerequisites": prereq, "assessedIn": assessed_in.get(c["name"], [])})
    sessions = []
    profiles = ctx.model_profiles()
    for doc in ctx.all_sessions():
        so = ctx.CM.session_obj(doc)
        if so["actor"] == learner:
            v = ctx.view_of(doc, None, profiles)
            if v["interactions"]:
                fp = v["footprints"][0]
                sessions.append({"id": v["id"], "scenario": so.get("context"), "startedAt": so.get("startedAt"),
                                 "answers": len(v["interactions"]), "energyWh": fp["totalEnergyWh"], "co2g": fp["totalCO2g"]})
    return {"learner": learner, "clusters": clusters, "outcomes": sorted(states.values(), key=lambda s: s["outcome"]),
            "attempts": [{k: a["_meta"].get(k) for k in ("attemptKey", "scenario", "scenarioName", "session", "status", "submittedAt",
                                                         "outcome", "proposed", "decidedBy", "reason", "clusters")} for a in atts],
            "sessions": sorted(sessions, key=lambda s: s["startedAt"] or "", reverse=True),
            "note": "Read from the StateChange records of the certification step. No credential class exists in the project models, "
                    "so this is a record of verified learning states, not a certificate."}


def find(doc, oid):
    return next((o for o in doc["objects"] if o.get("id") == oid), None)


# ------------------------------------------------------------------ assessment agent

RUBRIC_PROMPT = """You assess a learner's short written reflection for an AI literacy course.
For each criterion below, give a level: L0 = the reflection does not show it; L1 = names the idea in general terms;
L2 = applies it to the learner's own choices in this session, with a concrete example.
L1 and L2 need a quote copied exactly, word for word, from the reflection. Do not invent quotes.
Answer only with JSON of the form {"REFL-G03": {"level": "L0", "statement": "S1", "quote": ""}, ...}.

Criteria:
%s

Reflection:
\"\"\"%s\"\"\""""


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[“”\"'’‘]", "", s or "")).strip().lower()


def _sentence_for(quote, text):
    words = re.findall(r"[a-z0-9]+", quote.lower())
    if len(words) < 4:
        return None
    best = (0.0, None)
    for sent in re.split(r"(?<=[.!?;])\s+", text.strip()):
        have = re.findall(r"[a-z0-9]+", sent.lower())
        share = sum(w in have for w in words) / len(words)
        if share > best[0]:
            best = (share, sent.strip())
    return best[1] if best[0] >= 0.9 else None


def _rubric_levels(reflection, criteria):
    small = next((m for m in ctx.model_profiles() if m["installed"] and m["sizeClass"] == "small"), None)
    if not small:
        return {}, None, None
    desc = "\n".join("- %s: %s" % (c["key"], c["description"]) for c in criteria)
    payload = {"model": small["name"], "stream": False, "format": "json", "options": {"temperature": 0, "num_predict": 400},
               "messages": [{"role": "user", "content": RUBRIC_PROMPT % (desc, reflection)}]}
    with ctx.GEN_LOCK:
        run = ctx.METER.start()
        try:
            r = ctx.ollama("/api/chat", payload, timeout=180)
        finally:
            e = ctx.METER.stop(run)
    try:
        raw = json.loads(r["message"]["content"])
    except Exception:
        raw = {}
    return raw if isinstance(raw, dict) else {}, e, small


def _sessions(scenario_id, learner):
    """Views of the learner's sessions, derived from their core models."""
    profiles = ctx.model_profiles()
    for doc in ctx.all_sessions(scenario_id):
        if ctx.CM.session_obj(doc)["actor"] == learner:
            s = ctx.view_of(doc, None, profiles)
            if s["interactions"]:
                yield s


def _results(spec, required, judgments, cov, pas):
    """R-ACHIEVE per outcome, then R-DECIDE."""
    res = []
    for lo in spec["outcomes"]:
        c = comp_of(lo)
        js = [j for j in judgments if j["criterionKey"].endswith("-" + c)]
        fav = sum(1 for j in js if j["levelKey"] in ("IN_FAVOUR", "L1", "L2"))
        distinct = len({r for j in js for r in j["evidenceRefs"]})
        share = fav / len(js) if js else 0.0
        if len(js) < cov.get("min_evidence_per_competency", 1) or distinct < cov.get("min_distinct_answers", 1):
            out = "INSUFFICIENT"
        else:
            out = "SUPPORTED" if share >= pas.get("min_positive_share", 0.5) else "NOT_YET"
        res.append({"outcome": lo, "competency": c, "name": ctx.COMPETENCIES[c]["name"] if c in ctx.COMPETENCIES else c,
                    "required": c in required, "proposed": out, "final": None, "inFavour": fav, "against": len(js) - fav})
    return res


def overall(res, key):
    req = [r[key] for r in res if r["required"]]
    if not req or "INSUFFICIENT" in req:
        return "INSUFFICIENT_EVIDENCE"
    return "PASS" if all(x == "SUPPORTED" for x in req) else "NOT_YET"


def result_text(res, key):
    return "%s | %s" % (overall(res, key), "; ".join("%s %s%s" % (r["outcome"], r[key], "" if r["required"] else " (optional)") for r in res))


def assess(session_id, reflection):
    s0 = ctx.load_session(session_id)
    sc = ctx.load(ctx.scenario_path(s0["scenario"]))
    spec = spec_of(sc)
    if not spec:
        return {"error": "This scenario has no assessment specification: its feedback is formative only."}
    errs = check_scenario(sc)
    if errs:
        return {"error": " ".join(errs)}
    bp = _source(spec, "AssessmentBlueprint")
    cov, pas, tim = rules(bp["itemCoverageRules"]), rules(bp["passRules"]), rules(bp["timingRules"])
    clusters = [cert_obj(n) for n in bp["clusterReference"]]
    required = [c for cl in clusters for c in cl["mandatoryCompetencies"]]
    comps = [comp_of(lo) for lo in spec["outcomes"]]
    allowed = set(spec["allowedEvidence"])
    since = datetime.now() - timedelta(days=tim.get("evidence_window_days", 30))
    learner = s0["learner"]
    key = "att-" + uuid.uuid4().hex[:8]
    cdoc = load_context(sc)
    C = _context_obj(cdoc)
    P = participant(cdoc, learner, "LEARNER")
    trace_ad = next(a for a in spec["activities"] if a.endswith("-TRACE"))
    refl_ad = next(a for a in spec["activities"] if a.endswith("-REFLECT"))
    objs, evidence, judgments, findings = [], [], [], []
    occ_t = _ent("ActivityOccurrence", "OC-%s-TRACE" % key, _prov("OBSERVED_EVENT", "AIM-PRO prototype", ["sessions of %s in %s" % (learner, sc["id"])]),
                 attemptKey=key, status="COMPLETED", context=C["id"], learner=P["id"], activity=trace_ad, evidence=[])
    occ_r = _ent("ActivityOccurrence", "OC-%s-REFLECT" % key, _prov("OBSERVED_EVENT", "AIM-PRO prototype", ["reflection submitted by %s" % learner]),
                 attemptKey=key, status="COMPLETED" if (reflection or "").strip() else "SKIPPED", context=C["id"], learner=P["id"],
                 activity=refl_ad, evidence=[])

    def add_evidence(kind, content, when, occ, outcomes, sources):
        le = _ent("LearningEvidence", "LE-%s-%d" % (key, len(evidence) + 1), _prov("OBSERVED_EVENT", "AIM-PRO prototype", sources),
                  kind=kind, contentOrLocator=content, observedAt=when, context=C["id"], learner=P["id"],
                  activity=occ["activity"], occurrence=occ["id"], outcomes=outcomes)
        evidence.append(le)
        occ["evidence"].append(le["id"])
        return le

    # 1. Tool trace: each answer with an observation of the session rules becomes evidence and a judgment.
    sessions = list(_sessions(sc["id"], learner))
    if "TOOL_TRACE" in allowed:
        for s in sessions:
            inter = {i["id"]: i for i in s["interactions"] if not i.get("blocked")}
            per = {}
            for o in s["observations"]:
                if o["competency"] not in comps or not o.get("time") or datetime.fromisoformat(o["time"]) < since:
                    continue
                per.setdefault(o.get("interaction"), []).append(o)
            for iid, obs in per.items():
                i = inter.get(iid)
                content = ("%s/%s: %s, %s (%s), %.1f mWh. Asked: “%s”" % (s["id"], iid, i["activityName"], i["model"], i["modelClass"],
                           i["energyWh"] * 1000, i["prompt"][:200])) if i else "%s: %s" % (s["id"], obs[0]["text"])
                le = add_evidence("TOOL_TRACE", content, (i or obs[0])["time"], occ_t, sorted({"LO-" + o["competency"] for o in obs}),
                                  ["Sustainability::AIInteraction %s/%s" % (s["id"], iid) if i else "session %s" % s["id"]])
                gap = ((i or {}).get("intent") or {}).get("margin")
                uncertain = (i is not None and gap is not None and gap < ctx.TIE_MARGIN and not i.get("intentOverridden")
                             and not i["intent"].get("continued") and "embedding" in i["intent"].get("method", ""))
                for o in obs:
                    if uncertain:
                        findings.append({"_class": "aIm::Finding", "code": "ACTIVITY_UNCERTAIN", "target": le["id"], "severity": "WARNING",
                                         "reason": "The activity of this answer was uncertain (similarity gap %.3f), so “%s” may not apply." % (gap, o["text"]),
                                         "resolution": "Not judged. Ask the learner which activity it was."})
                        continue
                    judgments.append({"_class": "aIm::CriterionJudgment", "criterionKey": "TRACE-" + o["competency"],
                                      "levelKey": "IN_FAVOUR" if o["positive"] else "AGAINST", "reason": o["text"], "evidenceRefs": [le["id"]]})

    # 2. Reflection: rubric levels proposed by a small local model, kept only with a quote from the reflection.
    energy, model_name, levels = None, None, {}
    if (reflection or "").strip() and "REFLECTIVE_RECORD" in allowed:
        le = add_evidence("REFLECTIVE_RECORD", reflection.strip(), ctx.now(), occ_r, list(spec["outcomes"]), ["submitted by %s" % learner])
        rubric = aim_obj(spec["rubric"])
        crit = [c for c in rubric["criteria"] if c["key"].startswith("REFL-") and comp_of(c["outcomes"][0]) in comps]
        raw, energy, small = _rubric_levels(reflection, crit)
        model_name = small["name"] if small else None
        for c in crit:
            r = raw.get(c["key"]) if isinstance(raw.get(c["key"]), dict) else {}
            lvl = str(r.get("level", "L0")).upper()
            lvl = lvl if lvl in ("L0", "L1", "L2") else ("L" + lvl if lvl in ("0", "1", "2") else "L0")
            quote, st = str(r.get("quote") or "").strip(), str(r.get("statement") or "").strip()
            known = {x["id"] for g in ctx.COMPETENCIES[comp_of(c["outcomes"][0])]["greenComp"] for x in g["statements"]}
            st = st if st in known else ""
            levels[c["key"]] = {"level": lvl, "quote": quote, "statement": st}
            if lvl == "L0":
                continue
            if not (quote and _norm(quote) in _norm(reflection)):
                sentence = _sentence_for(quote, reflection)
                if not sentence:
                    levels[c["key"]].update(level="L0", proposed=lvl)
                    findings.append({"_class": "aIm::Finding", "code": "QUOTE_NOT_FOUND", "target": le["id"], "severity": "WARNING",
                                     "reason": "%s: the model proposed %s with a quote that is not in the reflection." % (c["key"], lvl),
                                     "resolution": "Not counted (R-AGG)."})
                    continue
                quote = sentence
                levels[c["key"]].update(quote=quote, note="the model shortened the quote; the learner's sentence is used")
            if st.startswith("A"):
                findings.append({"_class": "aIm::Finding", "code": "ATTITUDE_NOT_COUNTED", "target": le["id"], "severity": "INFORMATION",
                                 "reason": "%s %s rests on the attitude statement %s." % (c["key"], lvl, st),
                                 "resolution": "Reported, not counted towards a pass (R-AGG)."})
                continue
            judgments.append({"_class": "aIm::CriterionJudgment", "criterionKey": c["key"], "levelKey": lvl,
                              "reason": "“%s”%s" % (quote, " (GreenComp %s)" % st if st else ""), "evidenceRefs": [le["id"]]})
        if energy:   # the agent's call is a Core::ModelCall in the learner's session, with its own consumption
            ctx.record_agent_call(session_id, small, energy, "rubric scoring")
    if not evidence:
        return {"error": "No evidence in the last %d days: ask a question or write a reflection first." % tim.get("evidence_window_days", 30)}

    # 3. Evaluation proposal, the agent's task and its result.
    res = _results(spec, required, judgments, cov, pas)
    ag = aim_obj("AG-ASSESS")
    wt = _ent("WorkerTask", "WT-" + key, _prov("CONFIGURATION", "AIM-PRO prototype", [spec["id"]]), stepKey="assess", intent="ASSESS",
              brief="Propose a FORMAL Evaluation of %s against %s." % (learner, spec["id"]), expectedOutput="ASSESSMENT",
              specialization=ag["id"], activities=list(spec["activities"]), requiredCapabilities=copy.deepcopy(ag["capabilities"]))
    ev = _ent("Evaluation", "EV-%s-1" % key,
              _prov("GENERATED_PROPOSAL", "assessment-agent (AG-ASSESS)", [spec["id"], bp["name"] + " v" + bp["version"]] + ([model_name] if model_name else []),
                    "Rules of the session and rubric levels from %s." % (model_name or "no model")),
              mode="FORMAL", result=result_text(res, "proposed"), reviewPayloadKey="%s/EV-1" % key, context=C["id"],
              evidence=[e["id"] for e in evidence], specification=spec["id"], criterionJudgments=judgments, assistedBy=ag["id"])
    tr = _ent("TaskResult", "TR-" + key, _prov("GENERATED_PROPOSAL", "assessment-agent (AG-ASSESS)", [wt["id"]]), status="SUCCEEDED",
              content="Proposed %s from %d evidence item(s) and %d judgment(s)%s." % (overall(res, "proposed"), len(evidence), len(judgments),
                      "; rubric on %s used %.1f mWh, %s" % (model_name, energy["wh"] * 1000, energy["confidence"].lower()) if energy else ""),
              task=wt["id"], findings=findings, coverage=[r["outcome"] for r in res if r["inFavour"] + r["against"]])
    attempt = {"_class": "Attempt::AssessmentAttempt", "exerciseAttempt": [
        {"_class": "Attempt::ActivityAttempt", "asTeacher": False, "feedback": None},
        {"_class": "Attempt::ActivityAttempt", "asTeacher": False, "feedback": None}]}
    objs = [attempt, occ_t, occ_r] + evidence + [wt, tr, ev]
    C["activityOccurrences"] += [occ_t["id"], occ_r["id"]]
    doc = {"_meta": {"attemptKey": key, "scenario": sc["id"], "scenarioName": sc["name"], "learner": learner, "session": session_id,
                     "sessions": [s["id"] for s in sessions], "status": "PROPOSED", "submittedAt": ctx.now(), "spec": spec["id"],
                     "blueprint": bp["name"], "blueprintVersion": bp["version"], "clusters": bp["clusterReference"],
                     "rules": {"coverage": bp["itemCoverageRules"], "pass": bp["passRules"], "timing": bp["timingRules"], "integrity": bp["identifyIntegrityRules"]},
                     "results": res, "proposed": overall(res, "proposed"), "outcome": None, "evaluation": ev["id"], "finalEvaluation": None,
                     "rubric": {"model": model_name, "levels": levels},
                     "agentEnergy": {"wh": energy["wh"], "confidence": energy["confidence"]} if energy else None},
           "objects": objs}
    return _save(doc, cdoc)


# ------------------------------------------------------------------ educator decision, then the certification step

def decide(key, decision, educator, finals=None, reason=None):
    doc = load_attempt(key)
    m = doc["_meta"]
    if m["status"] != "PROPOSED":
        return {"error": "This attempt was already reviewed."}
    if decision not in ("APPROVE", "CHANGE", "REQUEST_REVISION"):
        return {"error": "Unknown decision."}
    if not (educator or "").strip():
        return {"error": "Give the reviewer's name."}
    if not (reason or "").strip():
        return {"error": "Give a reason: HumanDecision.reason is required."}
    sc = ctx.load(ctx.scenario_path(m["scenario"]))
    cdoc = load_context(sc)
    C = _context_obj(cdoc)
    A = participant(cdoc, educator.strip(), "ASSESSOR")
    ev1 = find(doc, m["evaluation"])
    now = ctx.now()

    def human(n, kind, target, why):
        hd = _ent("HumanDecision", "HD-%s-%d" % (key, n), _prov("HUMAN_DECISION", educator.strip(), [target["id"]]),
                  decision=kind, reason=why, decidedAt=now, reviewedPayloadKey=target["reviewPayloadKey"],
                  coveredPayloadKeys=[target["reviewPayloadKey"]], context=C["id"], decider=A["id"], target=_ref("Evaluation", target["id"]))
        doc["objects"].append(hd)
        target["humanDecision"] = hd["id"]
        return hd

    attempt = next(o for o in doc["objects"] if o["_class"] == "Attempt::AssessmentAttempt")
    if decision == "REQUEST_REVISION":
        human(1, "REQUEST_REVISION", ev1, reason.strip())
        attempt["feedback"] = reason.strip()
        m.update(status="RETURNED", decidedBy=educator.strip(), decidedAt=now, decision=decision, reason=reason.strip())
        return _save(doc, cdoc)

    for r in m["results"]:
        f = (finals or {}).get(r["competency"]) if decision == "CHANGE" else None
        r["final"] = f if f in ("SUPPORTED", "NOT_YET", "INSUFFICIENT") else r["proposed"]
    changed = [r for r in m["results"] if r["final"] != r["proposed"]]
    if changed:
        # The agent's proposal is rejected; the assessor's evaluation replaces it and is approved.
        human(1, "REJECT", ev1, "Marks changed: %s. %s" % (", ".join("%s %s to %s" % (r["outcome"], r["proposed"].lower(), r["final"].lower()) for r in changed), reason.strip()))
        ev2 = copy.deepcopy(ev1)
        ev2.update(id="EV-%s-2" % key, reviewPayloadKey="%s/EV-2" % key, result=result_text(m["results"], "final"),
                   provenance=_prov("HUMAN_DECISION", educator.strip(), [ev1["id"]], "The assessor changed the marks of %s." % ev1["id"]))
        ev2.pop("assistedBy", None)
        ev2.pop("humanDecision", None)
        doc["objects"].append(ev2)
        final_ev, hd = ev2, human(2, "APPROVE", ev2, reason.strip())
    else:
        final_ev, hd = ev1, human(1, "APPROVE", ev1, reason.strip())
    attempt["feedback"] = reason.strip()
    m.update(status="REVIEWED", decidedBy=educator.strip(), decidedAt=now, decision="CHANGE" if changed else "APPROVE",
             reason=reason.strip(), outcome=overall(m["results"], "final"), finalEvaluation=final_ev["id"])
    certify(doc, cdoc, final_ev, hd, A)
    return _save(doc, cdoc)


def certify(doc, cdoc, ev, hd, assessor):
    """Rules only: verify the learner's LearningStates (R-VERIFY), then record a satisfied OutcomeGroup when the
    blueprint's clusters are passed, active, their prerequisites satisfied (R-SAT) and the integrity rules hold."""
    m, C = doc["_meta"], _context_obj(cdoc)
    learner = participant(cdoc, m["learner"], "LEARNER")
    bp = cert_obj(m["blueprint"])
    idr, tim = rules(bp["identifyIntegrityRules"]), rules(bp["timingRules"])
    now = ctx.now()
    n = [0]

    def change(text, base, new, basis):
        n[0] += 1
        sc = _ent("StateChange", "SC-%s-%d" % (doc["_meta"]["attemptKey"], n[0]),
                  _prov("HUMAN_DECISION", "certification step (rules only, no language model)", [hd["id"], ev["id"]]),
                  baseVersion=base, newVersion=new, authorizationBasis=basis, change=text, recordedAt=now, context=C["id"],
                  cause=_ref("HumanDecision", hd["id"]))
        doc["objects"].append(sc)
        return sc

    # R-VERIFY: an APPROVE by an ASSESSOR verifies the states the final evaluation supports.
    progress = {"SUPPORTED": "ACQUIRED", "NOT_YET": "IN_PROGRESS", "INSUFFICIENT": "IN_PROGRESS"}
    for r in m["results"]:
        lid = "LS-%s-%s" % (learner["id"][2:], r["outcome"])
        ls = find(cdoc, lid)
        judged = r["inFavour"] + r["against"] > 0 or r["final"] != r["proposed"]
        if not judged:
            continue   # nothing was observed for this outcome: no state to verify
        new_p = progress[r["final"]]
        if not ls:
            ls = _ent("LearningState", lid, _prov("HUMAN_DECISION", "certification step", [hd["id"]]), progress="NOT_OBSERVED",
                      verification="UNVERIFIED", context=C["id"], learner=learner["id"], outcome=r["outcome"], basis=[])
            ls["version"] = "0"
            cdoc["objects"].append(ls)
            C["learningStates"].append(lid)
        old = (ls["progress"], ls["verification"], ls["version"])
        if old[0] == "ACQUIRED" and old[1] == "VERIFIED" and new_p != "ACQUIRED":
            continue   # a verified acquisition is not taken back by a later attempt
        ls.update(progress=new_p, verification="VERIFIED", version=str(int(ls["version"]) + 1),
                  provenance=_prov("HUMAN_DECISION", "certification step", [hd["id"], ev["id"]]))
        ls["basis"].append(ev["id"])
        change("LearningState %s: %s/%s to %s/VERIFIED" % (lid, old[0], old[1], new_p), old[2], ls["version"],
               "%s APPROVE by ASSESSOR %s; R-VERIFY; R-ACHIEVE" % (hd["id"], assessor["subjectKey"]))

    # Cluster achievement, one OutcomeGroup per cluster of the blueprint.
    report = []
    base = []
    if m["outcome"] != "PASS":
        base.append("The final result is %s, not PASS." % m["outcome"].replace("_", " ").lower())
    if idr.get("educator_review") == "required" and "ASSESSOR" not in assessor["roles"]:
        base.append("The blueprint requires an assessor's review.")
    if idr.get("same_learner"):
        others = {ctx.CM.session_obj(ctx.load_doc(s))["actor"] for s in m["sessions"]} - {m["learner"]}
        if others:
            base.append("Evidence comes from sessions of another learner (%s)." % ", ".join(sorted(others)))
    days = tim.get("evidence_window_days")
    if days:
        limit = datetime.fromisoformat(hd["decidedAt"]) - timedelta(days=days)
        old = [e["id"] for e in doc["objects"] if e["_class"] == "aIm::LearningEvidence" and e["id"] in ev["evidence"]
               and datetime.fromisoformat(e["observedAt"]) < limit]
        if old:
            base.append("%d evidence item(s) are older than the %d-day window." % (len(old), days))
    done = {(a["_learner"], a["change"].split(" ")[1], a.get("_version")) for a in achievements(m["learner"])}
    for cname in m["clusters"]:
        cl, og = cert_obj(cname), group_for(cname)
        reasons, notes = list(base), []
        if cl["status"] != "Active":
            reasons.append("Cluster %s is %s, not Active." % (cname, cl["status"]))
        for pq in (o for o in aim()["objects"] if o["_class"] == "aIm::Prerequisite" and o["dependent"]["id"] == og["id"]):
            target = aim_obj(pq["requiredTarget"]["id"])
            ok = all((find(cdoc, "LS-%s-%s" % (learner["id"][2:], lo)) or {}).get("progress") == "ACQUIRED"
                     and (find(cdoc, "LS-%s-%s" % (learner["id"][2:], lo)) or {}).get("verification") == "VERIFIED"
                     for lo in target["requiredOutcomes"])
            if not ok:
                (reasons if pq["kind"] == "MANDATORY" else notes).append(
                    "%s prerequisite %s (%s) is not satisfied (%s)." % (pq["kind"].lower(), target["id"], target["name"], pq["satisfactionRule"]))
        if any(d[0] == m["learner"] and d[1] == og["id"] for d in done):
            notes.append("%s was already satisfied for %s; nothing new is recorded." % (og["id"], m["learner"]))
            report.append({"cluster": cname, "group": og["id"], "recorded": False, "already": True, "reasons": [], "notes": notes})
            continue
        if reasons:
            report.append({"cluster": cname, "group": og["id"], "recorded": False, "reasons": reasons, "notes": notes})
            continue
        change("OutcomeGroup %s satisfied for %s (Certification Design::CompetencyCluster %s v%s, %s)"
               % (og["id"], learner["id"], cname, cl["version"], cl["proficiency"]), "0", "1",
               "%s APPROVE by ASSESSOR %s; %s; prerequisites of %s satisfied" % (hd["id"], assessor["subjectKey"], ev["specification"], og["id"]))
        report.append({"cluster": cname, "group": og["id"], "recorded": True, "reasons": [], "notes": notes})
    plan = _ent("TaskPlan", "TP-%s-CERT" % m["attemptKey"], _prov("HUMAN_DECISION", "certification step (rules only, no language model)", [hd["id"]]),
                request="Verify learning states and record cluster achievement after %s." % hd["id"], context=C["id"], tasks=[],
                expectedCoverage=[r["outcome"] for r in m["results"] if r["required"]],
                findings=[{"_class": "aIm::Finding", "code": "ACHIEVEMENT_RECORDED" if x["recorded"] else ("ALREADY_SATISFIED" if x.get("already") else "NOT_RECORDED"),
                           "target": x["group"], "severity": "INFORMATION" if x["recorded"] or x.get("already") else "BLOCKING",
                           "reason": " ".join(x["reasons"] + x["notes"]) or "All rules hold.",
                           "resolution": "StateChange recorded." if x["recorded"] else "Nothing recorded for the cluster."} for x in report])
    doc["objects"].append(plan)
    m["certification"] = {"checkedAt": now, "report": report}
