"""Builds the read-only copy of the prototype for GitHub Pages, in docs/.

It copies the pages (static/) and saves, under docs/snapshot/, the answer of every GET request the pages make for the
recorded data, read from the running server (python3 server.py). On github.io, static/common.js reads these files
instead of calling the server, and explains that asking, assessing and reviewing only work locally.

Usage, with the server running on port 8770:  python3 tools/build_pages.py
"""
import json
import os
import re
import shutil
import sys
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs")
SERVER = os.environ.get("PROTOTYPE_URL", "http://127.0.0.1:8770")
sys.path.insert(0, ROOT)


def key(path):
    """The same key as snapKey() in static/common.js."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path.lstrip("/"))


def enc(s):
    return urllib.parse.quote(s, safe="-_.!~*'()")


def get(path):
    with urllib.request.urlopen(SERVER + path, timeout=60) as r:
        return json.load(r)


def save(path, data):
    with open(os.path.join(OUT, "snapshot", key(path) + ".json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    shutil.copytree(os.path.join(ROOT, "static"), OUT)
    os.makedirs(os.path.join(OUT, "snapshot"))
    open(os.path.join(OUT, ".nojekyll"), "w").close()
    for f in os.listdir(OUT):   # read-only on any host (the organization's Pages use its own domain, not github.io)
        if f.endswith(".html"):
            p = os.path.join(OUT, f)
            with open(p, encoding="utf-8") as fh:
                s = fh.read()
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(s.replace('<meta charset="utf-8">', '<meta charset="utf-8">\n<meta name="static-snapshot" content="1">', 1))
    paths = ["/api/meta", "/api/scenarios", "/api/learners", "/api/coding/sessions"]
    for sc in get("/api/scenarios"):
        paths += ["/api/class/" + sc["id"], "/api/attempts?scenario=" + sc["id"]]
    sessions = sorted(f[:-5] for f in os.listdir(os.path.join(ROOT, "data", "sessions")) if f.endswith(".json"))
    for sid in sessions:
        doc = json.load(open(os.path.join(ROOT, "data", "sessions", sid + ".json"), encoding="utf-8"))
        s = doc["objects"][0]
        paths += ["/api/sessions/" + sid, "/api/sessions/%s/model" % sid,
                  "/api/attempts?scenario=%s&learner=%s" % (s["context"], enc(s["actor"]))]
    for learner in get("/api/learners"):
        paths += ["/api/learners/" + enc(learner), "/api/achievements?learner=" + enc(learner)]
    for cs in get("/api/coding/sessions"):
        paths.append("/api/coding/sessions/" + cs["id"])
    for f in sorted(os.listdir(os.path.join(ROOT, "data", "records"))):
        if f.startswith("att-") and f.endswith(".json"):
            paths.append("/api/attempts/" + f[:-5])
    paths += ["/api/designs"] + ["/api/designs/" + d for d in get("/api/designs")]
    alm = get("/api/alm/runs")
    paths += ["/api/alm/runs"] + ["/api/alm/runs/" + urllib.parse.quote(r["request"], safe="") for r in alm]
    paths += ["/api/sessions/%s/model" % s for s in sorted({r["session"] for r in alm})]
    for p in paths:
        save(p, get(p))
    for sc in get("/api/scenarios"):      # a scenario's estimate is a POST without side effects
        req = urllib.request.Request(SERVER + "/api/estimate", data=json.dumps(sc).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            save("/api/estimate/" + sc["id"], json.load(r))
    # The story route records that the learner read it, so it is computed here, without that side effect.
    import server
    import grid_hourly
    grid_hourly.CFG = json.load(open(os.path.join(ROOT, "grid.json"), encoding="utf-8"))
    for sid in sessions:
        v = server.load_session(sid)
        save("/api/sessions/%s/story" % sid, server.story(v, server.load(server.scenario_path(v["scenario"]))))
    print("docs/: %d pages and %d snapshot files" % (len([f for f in os.listdir(OUT) if f.endswith(".html")]), len(paths) + len(sessions)))


if __name__ == "__main__":
    main()
