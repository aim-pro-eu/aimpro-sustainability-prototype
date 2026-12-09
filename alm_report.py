"""What the ALM application reads back: the runs of its agents and what each used (GET /api/alm/runs...)."""
import os

import alm_gateway as AG
import coremodel as CM
import gateway as G


def _docs():
    if not os.path.isdir(AG.DIR):
        return []
    return [AG.ctx.load(os.path.join(AG.DIR, f)) for f in sorted(os.listdir(AG.DIR)) if f.endswith(".json")]


def _total(wf):
    return G._summary(wf["returns"]["consumption"]) if wf.get("returns") else {}


def runs(context=None):
    out = []
    for doc in _docs():
        s = CM.session_obj(doc)
        if context and s.get("context") != context:
            continue
        for a in s["activities"]:
            for wf in a["calls"]:
                ids = {st["id"] for st in wf["steps"]}
                t = _total(wf)
                out.append({"request": CM.note(a, "request", "alm"), "run": CM.note(wf, "run", "alm"), "session": s["id"],
                            "context": s.get("context"), "type": a["type"], "label": CM.note(a, "label", "alm"),
                            "started": wf["issuedAt"], "finished": bool(wf.get("returns")),
                            "routes": sorted({CM.note(st, "route", "alm") for st in wf["steps"] if st["_class"] == "Core::ModelCall"} - {None}),
                            "energyWh": t.get("energyWh"), "co2g": t.get("co2g"), "confidence": t.get("confidence"),
                            "violations": sum(v["request"] in ids for v in s["violations"])})
    return sorted(out, key=lambda r: r["started"], reverse=True)


def _step(st):
    c = (st.get("returns") or {}).get("consumption")
    return {"id": st["id"], "kind": st["_class"].split("::")[1], "agent": CM.note(st, "agent", "alm"), "tool": st.get("toolName"),
            "model": st.get("model"), "route": CM.note(st, "route", "alm"), "role": CM.note(st, "role", "alm"),
            "promptTokens": st.get("promptTokens"), "outputTokens": st.get("outputTokens"),
            "providerTokens": CM.note(st, "providerTokens", "alm"), "invokes": st.get("invokes", []),
            "consumption": G._summary(c) if c else None, "error": CM.note(st, "error", "alm")}


def run_report(request_id):
    for doc in _docs():
        s = CM.session_obj(doc)
        a = next((a for a in s["activities"] if CM.note(a, "request", "alm") == request_id), None)
        if not a:
            continue
        ids = {st["id"] for wf in a["calls"] for st in wf["steps"]}
        return {"request": request_id, "session": s["id"], "context": s.get("context"), "type": a["type"],
                "label": CM.note(a, "label", "alm"),
                "runs": [{"run": CM.note(wf, "run", "alm"), "workflow": wf["id"], "total": _total(wf) or None,
                          "annotations": [[x["key"], x["value"]] for x in wf.get("annotations", [])],
                          "steps": [_step(st) for st in wf["steps"]]} for wf in a["calls"]],
                "violations": [v for v in s["violations"] if v["request"] in ids],
                "observations": [{"positive": o["positive"], "text": o["text"]} for o in a["observations"]],
                "conformance": AG.validate(doc)}
    raise KeyError("no ALM run with request %s" % request_id)
