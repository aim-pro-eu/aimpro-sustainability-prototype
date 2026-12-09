"""A second energy source for model calls, read from a time-series store that a power meter writes to.

On this Mac the store is the InfluxDB of powerapi-configurator, fed every ~2 s by powermetrics_bridge.py (whole-machine
CPU/GPU/ANE power, and each process's share). On a Linux machine the same store can be fed by HWPC-Sensor + SmartWatts
(RAPL, per container); only measurement.json changes.

For every model call recorded in a session (both domains), a few seconds after it ends, this module:
  1. reads the samples that overlap the call and adds up to two EnergyConsumptionMetrics to the call's Consumption, each
     pointing to the primary metric it `corroborates` (whole machine: scope SYSTEM; the model runtime's processes: scope
     PROCESS). Totals and compositions keep using the primary metric only;
  2. writes one `ai_call` point per call back to the same store (domain, session, activity, model, energy by source, CO2),
     so Grafana shows the calls on the power timeline.
Past sessions are handled the same way when the server starts. Everything stays on this machine: the store must be on a
loopback address. Standard library only.
"""
import csv
import heapq
import io
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "measurement.json")
STATE_PATH = os.path.join(HERE, "data", "measurement_state.json")
LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}
PRIMARY = "Core::EnergyConsumptionMetric"

def _plain_load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _plain_save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


_io = {"load": _plain_load, "save": _plain_save}   # replaced by configure() with the server's own
_locks, _locks_guard = {}, threading.Lock()
_state_lock = threading.Lock()
_queue, _queued, _cv = [], set(), threading.Condition()
_worker = None
CFG, STORE, REASON = None, None, "not configured"
PRICE = None                    # grid_hourly.price, set by the server: gives new calls their CO2 when a session is saved


# ------------------------------------------------------------------ configuration and the store

def _env_file(path):
    out = {}
    try:
        for line in open(os.path.expanduser(path), encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


class Store:
    """InfluxDB 2.x over its HTTP API, on this machine only."""

    def __init__(self, cfg):
        env = _env_file(cfg.get("envFile", ""))
        self.url = (cfg.get("url") or env.get("INFLUXDB_URL") or "http://localhost:8086").rstrip("/")
        self.org = cfg.get("org") or env.get("INFLUXDB_ORG", "")
        self.bucket = cfg.get("bucket") or env.get("INFLUXDB_BUCKET", "")
        self.token = os.environ.get("INFLUXDB_TOKEN") or env.get("INFLUXDB_TOKEN", "")
        host = urllib.parse.urlparse(self.url).hostname or ""
        if host not in LOOPBACK:
            raise ValueError("the store %s is not on this machine; the prototype only reads local sources" % self.url)

    def _post(self, path, body, ctype, accept=None, timeout=15):
        req = urllib.request.Request(self.url + path, data=body.encode("utf-8"), method="POST")
        req.add_header("Authorization", "Token " + self.token)
        req.add_header("Content-Type", ctype)
        if accept:
            req.add_header("Accept", accept)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8")

    def query(self, flux):
        """Rows of a Flux query, as dicts (annotated CSV: '#' lines, then a header per table)."""
        text = self._post("/api/v2/query?org=" + urllib.parse.quote(self.org), flux, "application/vnd.flux", "text/csv")
        rows, header = [], None
        for row in csv.reader(io.StringIO(text)):
            if not row or row[0].startswith("#"):
                header = None if not row else header
                continue
            if header is None:
                header = row
                continue
            rows.append(dict(zip(header, row)))
        return rows

    def write(self, lines):
        if lines:
            self._post("/api/v2/write?org=%s&bucket=%s&precision=ns" % (urllib.parse.quote(self.org), urllib.parse.quote(self.bucket)),
                       "\n".join(lines), "text/plain; charset=utf-8")



def configure(load, save):
    """Reads measurement.json and starts the worker. Without the file, the module does nothing."""
    global CFG, STORE, REASON
    _io.update(load=load or _plain_load, save=save or _plain_save)
    if not os.path.exists(CONFIG_PATH):
        return
    CFG = json.load(open(CONFIG_PATH, encoding="utf-8"))
    if not CFG.get("enabled", True):
        REASON = "disabled in measurement.json"
        return
    try:
        STORE = Store(CFG["store"])
        REASON = None
    except Exception as e:
        STORE, REASON = None, str(e)
        return
    _start_worker()


def status():
    """For the pages: is the store there, and is the power meter writing to it."""
    out = {"configured": CFG is not None, "source": (CFG or {}).get("source"), "label": (CFG or {}).get("label"),
           "reachable": False, "lastSampleAgeS": None, "pending": len(_queued), "reason": REASON}
    if not STORE:
        return out
    sysq = CFG["system"]
    try:
        rows = STORE.query('from(bucket:"%s") |> range(start: -6h) |> filter(fn:(r)=> r._measurement=="%s" and r.%s=="%s" and r._field=="%s") '
                           '|> group() |> last()' % (STORE.bucket, sysq["measurement"], sysq["tag"], sysq["value"], sysq.get("field", "watts")))
        out["reachable"] = True
        if rows:
            out["lastSampleAgeS"] = round(time.time() - _ts(rows[0]["_time"]), 1)
    except Exception as e:
        out["reason"] = "the store does not answer: %s" % e
    with _state_lock:
        st = _state()
    counts = {}
    for v in st.values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    out["calls"] = counts
    return out


# ------------------------------------------------------------------ reading the samples of a call

def _ts(s):
    """An RFC 3339 time from the store, to epoch seconds."""
    s = s.replace("Z", "+00:00")
    if "." in s:
        head, rest = s.split(".", 1)
        frac, zone = rest[:rest.index("+")] if "+" in rest else rest, rest[rest.index("+"):] if "+" in rest else ""
        s = "%s.%s%s" % (head, frac[:6].ljust(6, "0"), zone)
    return datetime.fromisoformat(s).timestamp()


def _local(s):
    """A time stored by the prototype (local, without zone), to epoch seconds."""
    return datetime.fromisoformat(s).astimezone().timestamp()


def _rfc(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _integrate(samples, a, b, width):
    """Samples are (end time, watts), each the mean power over [t - width, t]. Returns the energy of [a, b] from the
    samples that overlap it, extrapolated to the parts no sample covers, with the share that was covered."""
    cov = e = 0.0
    used = 0
    for t, w in samples:
        lo, hi = max(a, t - width), min(b, t)
        if hi > lo:
            cov += hi - lo
            e += w * (hi - lo)
            used += 1
    dur = b - a
    if cov <= 0 or dur <= 0:
        return None
    mean = e / cov
    return {"wh": mean * dur / 3600.0, "meanW": mean, "coverage": cov / dur, "samples": used}


def measure(a, b):
    """Energy of the window [a, b] (epoch seconds) from the store: the whole machine and the model runtime's processes."""
    width = float(CFG.get("sampleSeconds", 2.0))
    rng = 'range(start: %s, stop: %s)' % (_rfc(a - 0.5), _rfc(b + width + 1))
    out = {}
    s = CFG["system"]
    rows = STORE.query('from(bucket:"%s") |> %s |> filter(fn:(r)=> r._measurement=="%s" and r.%s=="%s" and r._field=="%s") '
                       '|> keep(columns:["_time","_value"])' % (STORE.bucket, rng, s["measurement"], s["tag"], s["value"], s.get("field", "watts")))
    ticks = [(r["_time"], float(r["_value"])) for r in rows]
    out["system"] = _integrate([(_ts(t), w) for t, w in ticks], a, b, width)
    p = CFG.get("process")
    if p:
        names = " or ".join('r.%s=="%s"' % (p["tag"], n) for n in p["values"])
        rows = STORE.query('from(bucket:"%s") |> %s |> filter(fn:(r)=> r._measurement=="%s" and r._field=="%s" and (%s)) '
                           '|> keep(columns:["_time","_value"])' % (STORE.bucket, rng, p["measurement"], p.get("field", "watts"), names))
        per = {}
        for r in rows:
            per[r["_time"]] = per.get(r["_time"], 0.0) + float(r["_value"])
        # A tick of the machine where the processes are not in the bridge's table counts as 0 W for them.
        out["process"] = _integrate([(_ts(t), per.get(t, 0.0)) for t, _w in ticks], a, b, width) if per else None
    return out


# ------------------------------------------------------------------ the model side

def _calls(doc):
    """(call, its primary energy metric, the top workflow it belongs to) for every model call of a session. The calls of
    a PARALLEL workflow share the machine, so the workflow is measured as one window instead of each call."""
    found = []

    def visit(o, top):
        if o.get("_class") == "Core::ModelCall" or o.get("_class") == "Core::Workflow" and o.get("mode") == "PARALLEL":
            found.append((o, top))
        elif o.get("_class") == "Core::Workflow":
            for st in o.get("steps", []):
                visit(st, top or o)
    for a in doc["objects"][0].get("activities", []):
        for o in a.get("calls", []):
            visit(o, None)
    out = []
    for call, wf in found:
        ms = ((call.get("returns") or {}).get("consumption") or {}).get("metrics", [])
        prim = next((m for m in ms if m.get("_class") == PRIMARY and not m.get("corroborates")), None)
        if prim and prim.get("startTime") and prim.get("endTime"):
            if prim.get("measuredOn") not in (None, doc["objects"][0].get("device")):
                continue   # run elsewhere (a cloud provider): this machine's power says nothing about it
            out.append((call, prim, wf))
    return out


def _walk(x):
    if isinstance(x, list):
        for v in x:
            yield from _walk(v)
    elif isinstance(x, dict):
        if "_class" in x:
            yield x
        for k, v in x.items():
            if not k.startswith("_") and isinstance(v, (list, dict)):
                yield from _walk(v)


def _with_consumption(doc):
    return {o["id"]: o for o in _walk(doc["objects"]) if o.get("id") and ((o.get("returns") or {}).get("consumption"))}


def _carry(old, doc):
    """Keeps what the background workers added to the file (corroborating figures on any request, and the hourly
    CarbonIntensity records they use) when a handler saves a copy it read before they were added."""
    olds, news = _with_consumption(old), _with_consumption(doc)
    for rid, o in olds.items():
        extra = [m for m in o["returns"]["consumption"]["metrics"] if m.get("corroborates")]
        n = news.get(rid)
        if extra and n:
            ms = n["returns"]["consumption"]["metrics"]
            ids = {m["id"] for m in ms}
            ms.extend(m for m in extra if m["id"] not in ids)
    have = {o.get("id") for o in doc["objects"]}
    doc["objects"].extend(o for o in old["objects"][1:] if o.get("_class") == "Core::CarbonIntensity" and o.get("id") not in have)


def call_tags(doc, call, wf, domain):
    """The tags of a call's point in the store; the same for every write about this call, so fields merge."""
    objs = {o.get("id"): o for o in doc["objects"]}
    sess = doc["objects"][0]
    top = (wf or call)["id"]
    act = next((a for a in sess.get("activities", []) if any(c.get("id") == top for c in a.get("calls", []))), None)
    # a PARALLEL workflow is one point; its calls use one model here, so the first step's names it
    prof = objs.get(call.get("model") or next((st.get("model") for st in call.get("steps", [])), None)) or {}
    return {"domain": domain, "session": sess["id"], "activity": (act or {}).get("type", "none"), "model": prof.get("name") or call.get("model") or "?",
            "size": prof.get("sizeClass", "?"), "purpose": call.get("purpose") or ("parallel calls" if call.get("steps") else "model call"),
            "region": sess.get("zone") or "?", "who": sess.get("actor") or "?"}


def write_point(tags, fields, ts_s):
    if not STORE or not CFG.get("writeBack", {}).get("enabled", True):
        return False
    STORE.write(["%s,%s %s %d" % (CFG.get("writeBack", {}).get("measurement", "ai_call"), ",".join("%s=%s" % (k, _esc(v)) for k, v in sorted(tags.items())),
                                  ",".join("%s=%s" % (k, v) for k, v in fields.items()), int(ts_s * 1e9))])
    return True


def _lock(path):
    with _locks_guard:
        return _locks.setdefault(path, threading.Lock())


def save_doc(path, doc, domain):
    """Saves a session document without losing measurements added meanwhile, then schedules its new calls."""
    with _lock(path):
        if os.path.exists(path):
            try:
                _carry(_io["load"](path), doc)
            except Exception:
                pass
        if PRICE:
            try:
                PRICE(doc)
            except Exception:
                pass
        _io["save"](path, doc)
    schedule(path, doc, domain)


def _sid(doc):
    return doc["objects"][0]["id"]


def schedule(path, doc, domain):
    if not STORE:
        return
    lag = float(CFG.get("lagSeconds", 6))
    with _state_lock:
        st = _state()
    with _cv:
        for call, prim, _wf in _calls(doc):
            key = "%s/%s" % (_sid(doc), call["id"])
            if key in st or key in _queued:
                continue
            _queued.add(key)
            heapq.heappush(_queue, (_local(prim["endTime"]) + lag, key, path, domain, 0))
        _cv.notify()


def scan(dirs):
    """Schedules every recorded call that has not been looked at yet (past sessions included)."""
    for d, domain in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                try:
                    schedule(os.path.join(d, f), _io["load"](os.path.join(d, f)), domain)
                except Exception:
                    pass


def _state():
    try:
        return json.load(open(STATE_PATH, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _mark(key, status, **info):
    with _state_lock:
        st = _state()
        st[key] = dict(info, status=status, at=datetime.now().isoformat(timespec="seconds"))
        tmp = STATE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=0)
        os.replace(tmp, STATE_PATH)


def _start_worker():
    global _worker
    if _worker is None:
        _worker = threading.Thread(target=_run, name="external-meter", daemon=True)
        _worker.start()


def _run():
    while True:
        with _cv:
            while not _queue or _queue[0][0] > time.time():
                _cv.wait(timeout=max(0.5, _queue[0][0] - time.time()) if _queue else None)
            due, key, path, domain, tries = heapq.heappop(_queue)
        try:
            _process(key, path, domain)
            with _cv:
                _queued.discard(key)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            # The store is not answering: try again later, a few times, then leave it for the next start.
            with _cv:
                if tries < 5:
                    heapq.heappush(_queue, (time.time() + 30 * (tries + 1), key, path, domain, tries + 1))
                else:
                    _queued.discard(key)
        except Exception as e:  # a malformed record: note it and go on
            _mark(key, "error", error=str(e)[:200])
            with _cv:
                _queued.discard(key)


def _metric(prim, kind, r, label):
    width = float(CFG.get("sampleSeconds", 2.0))
    scope = "SYSTEM" if kind == "system" else "PROCESS"
    what = CFG["system"].get("describe", "whole machine") if kind == "system" else CFG["process"].get("describe", "model runtime processes")
    m = {"_class": PRIMARY, "id": "%s-%s" % (prim["id"], "XS" if kind == "system" else "XP"),
         "name": "%s energy, %s (%s)" % (label, what, CFG.get("label", CFG["source"].lower())), "unit": "Wh", "value": r["wh"],
         "confidence": "MEASURED" if r["coverage"] >= 0.5 else "ESTIMATED",
         "source": "%s: mean %.2f W over %d sample%s of %g s covering %d%% of the call, times its duration" % (
             CFG.get("label", CFG["source"]), r["meanW"], r["samples"], "" if r["samples"] == 1 else "s", width, round(100 * r["coverage"])),
         "startTime": prim["startTime"], "endTime": prim["endTime"], "scope": scope, "measuredBy": CFG["instrument"],
         "baselineSubtracted": False, "measuredOn": prim["measuredOn"], "corroborates": prim["id"]}
    if kind == "process":
        m["allocationRule"] = CFG["process"].get("allocationRule", "share of the measured power by process activity")
    return m


def _esc(v):
    return str(v).replace("\\", "\\\\").replace(",", "\\,").replace("=", "\\=").replace(" ", "\\ ")


def _process(key, path, domain):
    sid, cid = key.split("/", 1)
    doc = _io["load"](path)
    hit = next(((c, p, w) for c, p, w in _calls(doc) if c["id"] == cid), None)
    if not hit:
        _mark(key, "gone")
        return
    call, prim, wf = hit
    a, b = _local(prim["startTime"]), _local(prim["endTime"])
    res = measure(a, b) if b > a else {"system": None, "process": None}
    label = call.get("purpose") or "model call"
    new = [_metric(prim, k, res[k], label) for k in ("system", "process") if res.get(k)]
    if new:
        with _lock(path):
            doc = _io["load"](path)
            hit = next(((c, p, w) for c, p, w in _calls(doc) if c["id"] == cid), None)
            if hit:
                ms = hit[0]["returns"]["consumption"]["metrics"]
                ids = {m["id"] for m in ms}
                ms.extend(m for m in new if m["id"] not in ids)
                _io["save"](path, doc)
    # One point per call, back into the store, at the end of the call.
    co2 = next((m for m in call["returns"]["consumption"]["metrics"] if m.get("_class") == "Core::CO2EmissionMetric"
                and m.get("derivedFrom") == prim["id"] and not m.get("corroborates")), None)
    tags = call_tags(doc, call, wf, domain)
    fields = {"wh": prim["value"], "duration_s": round(b - a, 3), "measured": 1 if prim["confidence"] == "MEASURED" else 0}
    if co2:
        fields["co2_g"] = co2["value"]
    for k in ("system", "process"):
        if res.get(k):
            fields["wh_" + k] = res[k]["wh"]
            fields["coverage_" + k] = round(res[k]["coverage"], 3)
    for k in ("promptTokens", "outputTokens"):
        if call.get(k) is not None:
            fields[{"promptTokens": "prompt_tokens", "outputTokens": "output_tokens"}[k]] = "%di" % int(call[k])
    write_point(tags, fields, b)
    _mark(key, "added" if new else "no-samples", **({k: round(res[k]["wh"], 6) for k in ("system", "process") if res.get(k)}))
