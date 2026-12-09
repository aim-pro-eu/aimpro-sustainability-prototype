"""The carbon intensity of the grid, hour by hour, from Electricity Maps: the prototype's only source of it.

Only this module goes online, with the token in ~/.config/aimpro (grid.json says where), and it sends zone codes and
times only. It keeps an hourly cache per zone in data/grid_hourly: the latest hour of the zones in use (every few
minutes), the last day (every hour) and older hours when a stored call needs them.

Pricing never goes online: price(doc) reads the cache. It runs on every save of a session, so a call gets its CO2 when
it is recorded, from the value of its hour known then (Electricity Maps' latest, usually an estimate of the running
hour; failing that, the last hour known, at most three hours old). A pass every few minutes prices again once the final
value of the hour is in: the call then refers to a CarbonIntensity record that covers it and, when the energy was
measured and Electricity Maps did not estimate that hour, its CO2 is MEASURED. A call with no value at all for its
zone stays without CO2 until one is known. A workflow's CO2 is the sum of its steps'. Standard library only.
"""
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "grid.json")
CACHE_DIR = os.path.join(HERE, "data", "grid_hourly")
CFG, TOKEN, REASON = None, None, "not configured"
XM = None                       # external_meter: the shared per-file locks, load and save, and the store write-back
_dirs = []
_state = {"lastPass": None, "lastFetch": None, "priced": 0, "errors": 0, "lastError": None}
_cache_lock = threading.Lock()
_worker = None


# ------------------------------------------------------------------ configuration and the API

def configure(xm, dirs):
    global CFG, TOKEN, REASON, XM, _dirs
    XM, _dirs = xm, dirs
    if not os.path.exists(CONFIG_PATH):
        return
    CFG = json.load(open(CONFIG_PATH, encoding="utf-8"))
    if not CFG.get("enabled", True):
        REASON = "disabled in grid.json"
        return
    try:
        TOKEN = open(os.path.expanduser(CFG["tokenFile"]), encoding="utf-8").read().strip()
        REASON = None if TOKEN else "the token file is empty"
    except OSError:
        REASON = "no token file at %s" % CFG["tokenFile"]
    if TOKEN:
        os.makedirs(CACHE_DIR, exist_ok=True)
        _start()


def _tls():
    """Certificate checks stay on; the system's root certificates are added for Pythons installed without their own."""
    ctx = ssl.create_default_context()
    for f in ("/etc/ssl/cert.pem",):
        if os.path.exists(f):
            ctx.load_verify_locations(cafile=f)
    return ctx


_TLS = None


def _get(path, **params):
    global _TLS
    _TLS = _TLS or _tls()
    params.setdefault("emissionFactorType", CFG.get("emissionFactorType", "lifecycle"))
    url = "%s/%s?%s" % (CFG.get("api", "https://api.electricitymaps.com/v4").rstrip("/"), path, urllib.parse.urlencode(params))
    req = urllib.request.Request(url, headers={"auth-token": TOKEN, "User-Agent": "sustainability-prototype"})
    with urllib.request.urlopen(req, timeout=30, context=_TLS) as r:
        _state["lastFetch"] = datetime.now().isoformat(timespec="seconds")
        return json.load(r)


# ------------------------------------------------------------------ the hourly cache

def _hour_key(t):
    """The UTC hour (as a key like 2026-11-27T10:00:00Z) that contains epoch time t."""
    return datetime.fromtimestamp(t, timezone.utc).replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00:00Z")


def _key_epoch(k):
    return datetime.strptime(k, "%Y-%m-%dT%H:00:00Z").replace(tzinfo=timezone.utc).timestamp()


def _cache_path(zone):
    return os.path.join(CACHE_DIR, "%s.json" % zone.replace("/", "_"))


def _load_cache(zone):
    try:
        return json.load(open(_cache_path(zone), encoding="utf-8"))
    except (OSError, ValueError):
        return {"zone": zone, "hours": {}, "historyAt": None}


def _save_cache(c):
    tmp = _cache_path(c["zone"]) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=0)
    os.replace(tmp, _cache_path(c["zone"]))


def _merge(c, rows):
    for r in rows:
        if r.get("carbonIntensity") is None:
            continue
        k = datetime.fromisoformat(r["datetime"].replace("Z", "+00:00")).strftime("%Y-%m-%dT%H:00:00Z")
        c["hours"][k] = {"g": r["carbonIntensity"], "estimated": bool(r.get("isEstimated")), "method": r.get("estimationMethod"),
                         "factor": r.get("emissionFactorType"), "updatedAt": r.get("updatedAt")}


def _fill(zone, keys):
    """Makes sure the cache has the given hours: the last day through /history, older hours through /past-range."""
    with _cache_lock:
        c = _load_cache(zone)
        missing = sorted(k for k in keys if k not in c["hours"] and k not in c.setdefault("absent", []))
        if not missing:
            return c
        now = time.time()
        recent = [k for k in missing if now - _key_epoch(k) < 23 * 3600]
        older = [k for k in missing if k not in recent]
        if recent and (not c.get("historyAt") or now - c["historyAt"] > 20 * 60):
            _merge(c, _get("carbon-intensity/history", zone=zone).get("history", []))
            c["historyAt"] = now
        span = timedelta(days=int(CFG.get("pastRangeDays", 7)))
        i = 0
        while i < len(older):
            start = datetime.strptime(older[i], "%Y-%m-%dT%H:00:00Z").replace(tzinfo=timezone.utc)
            end = start + span
            _merge(c, _get("carbon-intensity/past-range", zone=zone, start=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                           end=end.strftime("%Y-%m-%dT%H:%M:%SZ")).get("data", []))
            while i < len(older) and datetime.strptime(older[i], "%Y-%m-%dT%H:00:00Z").replace(tzinfo=timezone.utc) < end:
                i += 1
        # Hours Electricity Maps did not return are remembered, so they are not asked for again.
        c["absent"] = sorted(set(c["absent"]) | {k for k in older if k not in c["hours"]})
        _save_cache(c)
        return c


# ------------------------------------------------------------------ reading the cache (offline)

def _local(s):
    return datetime.fromisoformat(s).astimezone().timestamp()


def hour_value(zone, t, fallback=True):
    """(hour key, cached value, exact) for the hour containing epoch t in a zone; with fallback, the last hour known
    before t, at most three hours old, when that hour is not known yet. None when nothing applies."""
    c = _load_cache(zone)
    key = _hour_key(t)
    if key in c["hours"]:
        return key, c["hours"][key], True
    if fallback:
        before = [k for k in c["hours"] if _key_epoch(k) <= t and t - _key_epoch(k) <= 3 * 3600]
        if before:
            k = max(before)
            return k, c["hours"][k], False
    return None


def typical(zone, days=7):
    """The mean intensity of a zone over the cached hours of the last days: for estimates and comparisons only."""
    c = _load_cache(zone)
    now = time.time()
    vals = [h["g"] for k, h in c["hours"].items() if 0 <= now - _key_epoch(k) <= days * 86400]
    if not vals:
        return None
    return {"zone": zone, "gCO2PerKWh": round(sum(vals) / len(vals), 1), "hours": len(vals), "days": days,
            "source": "Electricity Maps, mean of %d hourly values over the last %d days" % (len(vals), days)}


def zones_cached():
    return sorted(f[:-5] for f in os.listdir(CACHE_DIR) if f.endswith(".json")) if os.path.isdir(CACHE_DIR) else []


# ------------------------------------------------------------------ pricing a session (offline)

def _requests(doc):
    """(request, its top workflow or None) for every request that has a consumption, steps before their workflow."""
    out = []

    def visit(o, top):
        for st in o.get("steps", []):
            visit(st, top or o)
        out.append((o, top))
    for a in doc["objects"][0].get("activities", []):
        for c in a.get("calls", []):
            visit(c, None)
    return [(r, w) for r, w in out if (r.get("returns") or {}).get("consumption")]


def _primary(metrics, cls):
    return next((m for m in metrics if m["_class"] == cls and not m.get("corroborates")), None)


def _ci_id(zone, key):
    return "EM-%s-%sZ" % (zone, key[:13])


def _ci_record(zone, key, h):
    start = datetime.strptime(key, "%Y-%m-%dT%H:00:00Z").replace(tzinfo=timezone.utc).astimezone()
    end_h = "%02d" % ((int(key[11:13]) + 1) % 24)
    return {"_class": "Core::CarbonIntensity", "id": _ci_id(zone, key), "zone": zone,
            "validFrom": start.strftime("%Y-%m-%dT%H:%M"), "validTo": (start + timedelta(minutes=59)).strftime("%Y-%m-%dT%H:%M"),
            "gCO2PerKWh": float(h["g"]), "estimated": bool(h.get("estimated")),
            "source": "Electricity Maps (API v4), %s emission factors, hour %s-%s:00 UTC%s%s" % (
                h.get("factor") or "lifecycle", key[11:16], end_h,
                ", estimated by Electricity Maps (%s)" % h.get("method") if h.get("estimated") else ", measured",
                "; updated %s" % h["updatedAt"][:16] if h.get("updatedAt") else "")}


def _same(a, b):
    return all(a.get(k) == b.get(k) for k in ("gCO2PerKWh", "estimated", "validFrom", "validTo", "zone"))


def _zone_for(roots, em, zone):
    """The zone whose hourly intensity prices a figure: the zone of the device it was measured on, else the session's.
    None for a cloud device with no zone stated (its data centre is not known, so the figure gets no CO2)."""
    dev = roots.get(em.get("measuredOn"))
    if not dev or dev.get("_class") != "Core::DeviceContext":
        return zone
    if dev.get("zone"):
        return dev["zone"]
    return None if dev.get("deviceType") == "CLOUD_VM" else zone


def price(doc, domain=None, final_only=False):
    """Gives every request of the session its CO2 from the cached hourly intensity of the session's zone, and
    re-prices requests whose hour has a newer value. Returns (number of figures added or changed, store points)."""
    sess = doc["objects"][0]
    zone = sess.get("zone")
    if not zone or not CFG:
        return 0, []
    roots = {o.get("id"): o for o in doc["objects"]}
    changed, points = 0, []
    for r, wf in _requests(doc):
        ms = r["returns"]["consumption"]["metrics"]
        em = _primary(ms, "Core::EnergyConsumptionMetric")
        if not em or not em.get("startTime"):
            continue
        old_co2 = [m for m in ms if m["_class"] == "Core::CO2EmissionMetric" and m.get("corroborates")]
        for m in old_co2:                       # figures of the earlier annual-plus-hourly scheme
            ms.remove(m)
            changed += 1
        co2 = _primary(ms, "Core::CO2EmissionMetric")
        if r["_class"] == "Core::Workflow":
            parts = [_primary(st.get("returns", {}).get("consumption", {}).get("metrics", []), "Core::CO2EmissionMetric")
                     for st in r.get("steps", []) if (st.get("returns") or {}).get("consumption")]
            if not parts or any(p is None for p in parts):
                continue
            confs = {p["confidence"] for p in parts}
            new = {"_class": "Core::CO2EmissionMetric", "id": (co2 or {}).get("id") or em["id"][:-2] + "-C", "name": "sum of %s" % r["id"],
                   "unit": "gCO2e", "value": sum(p["value"] for p in parts), "confidence": confs.pop() if len(confs) == 1 else "HYBRID",
                   "source": "sum of %d step(s), each with the carbon intensity of its hour (Electricity Maps)" % len(parts),
                   "startTime": em["startTime"], "endTime": em["endTime"], "derivedFrom": em["id"],
                   "usingIntensity": max(parts, key=lambda p: p["value"])["usingIntensity"]}
        else:
            rzone = _zone_for(roots, em, zone)
            if not rzone:
                continue
            a, b = _local(em["startTime"]), _local(em["endTime"])
            hit = hour_value(rzone, (a + b) / 2, fallback=not final_only)
            if not hit:
                continue
            key, h, exact = hit
            ci = _ci_record(rzone, key, h)
            if ci["id"] in roots:
                if not _same(roots[ci["id"]], ci):
                    roots[ci["id"]].update(ci)
            else:
                doc["objects"].append(ci)
                roots[ci["id"]] = ci
            measured = em["confidence"] == "MEASURED" and exact and not h.get("estimated")
            new = {"_class": "Core::CO2EmissionMetric", "id": (co2 or {}).get("id") or em["id"][:-2] + "-C",
                   "name": (em.get("name") or r["id"]).replace(" energy", "") + " CO2", "unit": "gCO2e",
                   "value": em["value"] / 1000.0 * h["g"], "confidence": "MEASURED" if measured else "ESTIMATED",
                   "source": "energy x %g gCO2/kWh (%s, Electricity Maps, %s %s-%s:00 UTC%s)" % (
                       h["g"], rzone, key[:10], key[11:16], "%02d" % ((int(key[11:13]) + 1) % 24),
                       ", estimated hour" if h.get("estimated") else ", measured hour") +
                       ("" if exact else "; the hour of the call was not known yet, so the last known hour was used"),
                   "startTime": em["startTime"], "endTime": em["endTime"], "derivedFrom": em["id"], "usingIntensity": ci["id"]}
        if co2 and all(co2.get(k) == new.get(k) for k in ("value", "confidence", "usingIntensity", "source")):
            continue
        if co2:
            co2.clear()
            co2.update(new)
        else:
            ms.insert(ms.index(em) + 1, new)
        changed += 1
        if r["_class"] == "Core::ModelCall" and domain and XM:
            g = (roots.get(new["usingIntensity"]) or {}).get("gCO2PerKWh")
            points.append((XM.call_tags(doc, r, wf, domain), {"co2_g": new["value"], **({"g_per_kwh": g} if g is not None else {})},
                           _local(em["endTime"])))
    # hourly records no figure uses any more (a last-known hour replaced by the call's own hour)
    used = {m.get("usingIntensity") for m in _walk(doc["objects"]) if m.get("_class") == "Core::CO2EmissionMetric"}
    doc["objects"][:] = [o for o in doc["objects"] if o.get("_class") != "Core::CarbonIntensity" or o.get("id") in used]
    return changed, points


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


def _needs(doc):
    """(zone, hour key) of the requests whose hour has ended and is not final in the session yet."""
    zone = doc["objects"][0].get("zone")
    if not zone:
        return set()
    lag = 60 * float(CFG.get("lagMinutes", 10))
    roots = {o.get("id"): o for o in doc["objects"]}
    out = set()
    for r, _w in _requests(doc):
        if r["_class"] == "Core::Workflow":
            continue
        ms = r["returns"]["consumption"]["metrics"]
        em, co2 = _primary(ms, "Core::EnergyConsumptionMetric"), _primary(ms, "Core::CO2EmissionMetric")
        if not em or not em.get("startTime"):
            continue
        key = _hour_key((_local(em["startTime"]) + _local(em["endTime"])) / 2)
        if _key_epoch(key) + 3600 + lag > time.time():
            continue
        ci = roots.get((co2 or {}).get("usingIntensity"))
        if not co2 or not ci or ci["id"] != _ci_id(zone, key) or ci.get("estimated") or any(m.get("corroborates") for m in ms if m["_class"] == "Core::CO2EmissionMetric"):
            out.add((zone, key))
    return out


# ------------------------------------------------------------------ the worker

def _refresh_latest(zones):
    """The running hour of the zones in use, so calls made now can be priced offline."""
    for zone in zones:
        with _cache_lock:
            c = _load_cache(zone)
            if c.get("latestAt") and time.time() - c["latestAt"] < 60 * float(CFG.get("latestMinutes", 10)):
                continue
            _merge(c, [_get("carbon-intensity/latest", zone=zone)])
            c["latestAt"] = time.time()
            _save_cache(c)


def _zones_in_use(docs):
    zones = set(CFG.get("keepFresh", []))
    for path, _dom in docs:
        try:
            z = XM._io["load"](path)["objects"][0].get("zone")
            if z:
                zones.add(z)
        except Exception:
            pass
    return zones


def run_pass():
    """Refreshes the running hour of the zones in use, fetches the ended hours stored calls need, and re-prices."""
    docs = []
    for d, domain in _dirs:
        if os.path.isdir(d):
            docs += [(os.path.join(d, f), domain) for f in sorted(os.listdir(d)) if f.endswith(".json")]
    try:
        _refresh_latest(_zones_in_use(docs))
    except (urllib.error.URLError, OSError, ValueError) as e:
        _state["errors"] += 1
        _state["lastError"] = "latest: %s" % e
    need = {}
    for path, _dom in docs:
        try:
            for zone, key in _needs(XM._io["load"](path)):
                need.setdefault(zone, set()).add(key)
        except Exception:
            continue
    for zone, keys in need.items():
        try:
            c = _fill(zone, keys)
            # an hour still estimated is asked again through /history while it is in the last day
            if any(c["hours"].get(k, {}).get("estimated") for k in keys) and time.time() - (c.get("historyAt") or 0) > 3600:
                with _cache_lock:
                    c = _load_cache(zone)
                    _merge(c, _get("carbon-intensity/history", zone=zone).get("history", []))
                    c["historyAt"] = time.time()
                    _save_cache(c)
        except (urllib.error.URLError, OSError, ValueError) as e:
            _state["errors"] += 1
            _state["lastError"] = "%s: %s" % (zone, e)
    total = 0
    for path, domain in docs:
        with XM._lock(path):
            doc = XM._io["load"](path)
            n, points = price(doc, domain)
            if n:
                XM._io["save"](path, doc)
        total += n
        for tags, fields, ts in points:
            try:
                XM.write_point(tags, fields, ts)
            except Exception:
                pass
    _state["priced"] += total
    _state["lastPass"] = datetime.now().isoformat(timespec="seconds")
    return total


def _start():
    global _worker
    if _worker is None:
        def loop():
            while True:
                try:
                    run_pass()
                except Exception as e:
                    _state["errors"] += 1
                    _state["lastError"] = str(e)[:200]
                time.sleep(60 * float(CFG.get("passMinutes", 5)))
        _worker = threading.Thread(target=loop, name="grid-hourly", daemon=True)
        _worker.start()


def status():
    return {"configured": CFG is not None and TOKEN is not None, "provider": (CFG or {}).get("provider"), "reason": REASON,
            "zones": zones_cached(), **_state}
