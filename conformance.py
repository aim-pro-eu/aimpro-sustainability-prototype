"""Checks prototype objects against the snapshot of the Jjodel metamodels (models/jjodel_snapshot.txt).

An object is a dict with "_class" set to "Metamodel::Class" (or a bare class name of the expected metamodel).
Every other key must be a feature of that class or of a superclass. Attributes are checked for type and
enumeration literals, containments recursively, and references must name an object of a compatible class
in the index given by the caller. Bounds are checked on every feature.
"""
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
STRINGS = {"EString", "Text", "Identifier", "Version", "Timestamp", "Locator", "EDate"}
NUMBERS = {"EDouble", "EInt", "Number", "EFloat", "ELong"}


def load(path=os.path.join(ROOT, "models", "jjodel_snapshot.txt")):
    mms, mm, cls = {}, None, None
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("== "):
            mm = line[3:].strip()
            mms[mm] = {"classes": {}, "enums": {}}
            continue
        m = re.match(r"enum (\S+) \{(.*)\}$", line)
        if m:
            mms[mm]["enums"][m.group(1)] = [x.strip() for x in m.group(2).split(",")]
            continue
        m = re.match(r"(abstract )?class (\S+)(?: extends (.+))?$", line)
        if m:
            cls = {"abstract": bool(m.group(1)), "extends": [q(x.strip(), mm) for x in (m.group(3) or "").split(",") if x.strip()],
                   "features": {}}
            mms[mm]["classes"][m.group(2)] = cls
            continue
        m = re.match(r"\s+(<> |-> )?(\S+): (\S+) \[(\d+)\.\.(\d+|\*)\]", line)
        if m:
            kind = {"<> ": "containment", "-> ": "reference"}.get(m.group(1), "attribute")
            cls["features"][m.group(2)] = {"kind": kind, "type": m.group(3) if m.group(3) == "?" else q(m.group(3), mm),
                                           "lower": int(m.group(4)), "upper": -1 if m.group(5) == "*" else int(m.group(5))}
    return mms


def q(name, mm):
    return name if "::" in name or name in STRINGS | NUMBERS | {"EBoolean", "?"} else "%s::%s" % (mm, name)


MMS = load()
MMS.update(load(os.path.join(ROOT, "models", "core_metamodel.txt")))


def lookup(qname):
    mm, _, name = qname.partition("::")
    return MMS.get(mm, {}).get("classes", {}).get(name)


def enum(qname):
    mm, _, name = qname.partition("::")
    return MMS.get(mm, {}).get("enums", {}).get(name)


def supers(qname):
    out, todo = [], [qname]
    while todo:
        c = todo.pop()
        if c not in out:
            out.append(c)
            todo += (lookup(c) or {}).get("extends", [])
    return out


def features(qname):
    f = {}
    for c in reversed(supers(qname)):
        f.update((lookup(c) or {}).get("features", {}))
    return f


def conforms(qname, expected):
    return expected in supers(qname)


def check(obj, expected=None, index=None, path="", mm_hint=None):
    """Returns a list of problems; empty means the object conforms."""
    errs = []
    if not isinstance(obj, dict) or "_class" not in obj:
        return ["%s: not a model object" % (path or "object")]
    qname = obj["_class"] if "::" in obj["_class"] else q(obj["_class"], mm_hint or (expected or "::").split("::")[0])
    here = path or "%s %s" % (qname, obj.get("id") or obj.get("name") or "")
    c = lookup(qname)
    if not c:
        return ["%s: unknown class %s" % (here, qname)]
    if c["abstract"]:
        errs.append("%s: %s is abstract" % (here, qname))
    if expected and not conforms(qname, expected):
        errs.append("%s: %s is not a %s" % (here, qname, expected))
    feats = features(qname)
    for k in obj:
        if not k.startswith("_") and k not in feats:
            errs.append("%s: %s has no feature '%s'" % (here, qname, k))
    for name, f in feats.items():
        v = obj.get(name)
        vals = v if isinstance(v, list) else ([] if v is None else [v])
        if f["upper"] == 1 and isinstance(v, list):
            errs.append("%s.%s: one value expected, got a list" % (here, name))
        if len(vals) < f["lower"]:
            errs.append("%s.%s: at least %d value(s) required" % (here, name, f["lower"]))
        if f["upper"] != -1 and len(vals) > f["upper"]:
            errs.append("%s.%s: at most %d value(s)" % (here, name, f["upper"]))
        for k, x in enumerate(vals):
            p = "%s.%s%s" % (here, name, "[%d]" % k if isinstance(v, list) else "")
            t = f["type"]
            if f["kind"] == "attribute":
                lits = enum(t) if "::" in t else None
                if lits is not None:
                    if x not in lits:
                        errs.append("%s: '%s' is not a literal of %s" % (p, x, t))
                elif t in STRINGS and not isinstance(x, str):
                    errs.append("%s: text expected" % p)
                elif t in NUMBERS and (not isinstance(x, (int, float)) or isinstance(x, bool)):
                    errs.append("%s: number expected" % p)
                elif t == "EBoolean" and not isinstance(x, bool):
                    errs.append("%s: boolean expected" % p)
            elif f["kind"] == "containment":
                errs += check(x, t, index, p, t.split("::")[0])
            else:
                if not isinstance(x, str) or not x:
                    errs.append("%s: a reference (object id or name) expected" % p)
                elif index is not None:
                    target = index.get(x)
                    if target is None:
                        errs.append("%s: '%s' does not resolve" % (p, x))
                    elif not conforms(target, t):
                        errs.append("%s: '%s' is a %s, not a %s" % (p, x, target, t))
    return errs


def index_of(objects, extra=None):
    """Maps ids (aIm entities) and names (named elements) to classes, including contained objects."""
    idx = dict(extra or {})

    def walk(o, mm):
        if isinstance(o, list):
            for x in o:
                walk(x, mm)
        elif isinstance(o, dict) and "_class" in o:
            qn = o["_class"] if "::" in o["_class"] else q(o["_class"], mm)
            key = o.get("id") or o.get("name")
            if isinstance(key, str) and not conforms(qn, "aIm::EntityRef") and not conforms(qn, "Core::ExternalRef"):
                idx[key] = qn
            for k, v in o.items():
                if not k.startswith("_"):
                    walk(v, qn.split("::")[0])
    walk(objects, "aIm")
    return idx
