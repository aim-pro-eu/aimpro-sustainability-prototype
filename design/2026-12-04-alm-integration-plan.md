# ALM agents as a third domain: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record every run of the AIM-PRO ALM agents as an instance of the core metamodel, measure (local) or estimate
(OpenRouter) each model call, enforce sustainability constraints at the call, and give the ALM application an API to read
the result.

**Architecture:** The prototype server gains an OpenAI-compatible endpoint (`/alm/v1/chat/completions`) that checks
constraints, forwards to Ollama (measured with the existing power meter) or OpenRouter (estimated from tokens), and
records a `Core::ModelCall` in the Workflow of the run named by `X-ALM-*` headers. A second endpoint receives their
content-free events and places the calls in steps (`Core::ToolCall` that `invokes` them), adds retrievals and verdicts,
and composes the run's consumption. A local copy of their repository gets a small bridge module that adds the headers
and forwards the events.

**Tech Stack:** Python 3 standard library only on our side (`unittest` for tests). Their copy: Python 3.12 venv with
their pinned `requirements.txt` (CrewAI 1.15.18, httpx 0.28.1, pydantic 2.12.5). Ollama 0.34.0 with `qwen3.8:latest`,
`gemma3:4b`.

**Spec:** `design/2026-12-04-alm-integration-design.md`

## Global Constraints

- The core metamodel (`models/core_metamodel.txt`) and the 8 Jjodel metamodels are not changed.
- Our side stays standard library only; no new dependency in `aimpro_prototype`.
- The OpenRouter token is read from `~/.config/aimpro/openrouter_token` (chmod 600), put there by the user; never
  printed, logged, stored in a record or copied into a repository.
- Prompts and answers are stored for local calls only; OpenRouter calls keep tokens and timings only.
- OpenRouter calls go to free models only (`provider.max_price` 0 for prompt and completion).
- The gateway endpoints accept loopback callers only.
- Their repository is used through a local copy at `../alm-aimpro-copy`, on a local branch
  `aimpro-integration` whose push URL is disabled. Nothing is pushed or proposed to `aim-pro-eu`.
- No commits unless the user asks; when asked, commit as
  the owner's own git identity with no Claude attribution.
- UI text compact, no gradients, pills, emojis or decorative cards; follow the existing pages' style.
- Tests on our side: `python3 -m unittest discover -s tests -v` from `aimpro_prototype/`, with
  `ALM_DATA_DIR` pointing to a temporary directory (the tests set it).

## File structure

| File | Responsibility |
|---|---|
| `models/alm_model.json` (create) | ALM domain instances: activity types, objective, observation rules, constraints, instruments, cloud model profile |
| `alm_gateway.py` (create) | Session/run records, the chat-completion endpoint: constraints, forwarding, measuring, recording |
| `alm_events.py` (create) | Their events to steps, retrievals, verdicts, composition at run end |
| `alm_report.py` (create) | Read side: `runs()`, `run_report()` |
| `grid_hourly.py` (modify) | Price a figure with the zone of the device it was measured on |
| `external_meter.py` (modify) | No second measurement for calls not run on this machine |
| `server.py` (modify) | Routes, module wiring, records list, session model route for ALM sessions |
| `static/alm.html` (create), `static/common.js` (modify) | Runs page and its link in the top bar |
| `tests/__init__.py`, `tests/alm_fakes.py`, `tests/test_alm_*.py` (create) | Tests with a fake server context and fake upstream |
| `README.md`, `design/2026-12-04-alm-integration-design.md` (modify) | Third domain documented |
| `alm-aimpro-copy/agent_system/aimpro.py` (create, their copy) | Headers interceptor, event forwarding, CLI run binding |
| `alm-aimpro-copy/agent_system/events.py`, `runtime.py`, `orchestrator.py`, `learning/__main__.py`, `main.py`, `model.properties` (modify, their copy) | The hooks |
| `alm-aimpro-copy/tests/test_aimpro_bridge.py`, `alm-aimpro-copy/aimpro_profile.sh`, `alm-aimpro-copy/aimpro_runs.sh` (create, their copy) | Bridge test, profile switch, comparison runs |

---

### Task 1: The ALM domain model

**Files:**
- Create: `models/alm_model.json`
- Create: `tests/__init__.py` (empty), `tests/test_alm_model.py`

**Interfaces:**
- Produces: object ids used by later tasks: activity types `alm_preparation`, `alm_learning`, `alm_unspecified`;
  objective `OBJ-ALM-FRUGAL`; rules `OR-ALM-WITHIN`, `OR-ALM-OVER`; constraints `C-ALM-LEARN-WARN`,
  `C-ALM-LEARN-SUB`, `C-ALM-PREP-WARN`; instruments `MI-ESTIMATE-SCALED`, `MI-ESTIMATE-RETRIEVAL`; cloud profile
  `openrouter/nvidia/nemotron-3.5-super-vl:free`. Annotation keys (source `alm`): `substitute` and `maxTokens` on
  constraints; `referenceModel`, `activeParamsB`, `paramSource`, `assumedZone` on cloud profiles.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_alm_model.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import coremodel as CM  # noqa: E402


class AlmModel(unittest.TestCase):
    def setUp(self):
        self.dom = CM.Domain("alm_model.json")

    def test_every_object_conforms(self):
        idx = CM.K.index_of(self.dom.objects)
        errors = [e for o in self.dom.objects for e in CM.K.check(o, None, idx)]
        self.assertEqual(errors, [])

    def test_types_constraints_and_profile(self):
        self.assertEqual({t["id"] for t in self.dom.of_class("ActivityType")} >= {"alm_preparation", "alm_learning", "alm_unspecified"}, True)
        sub = self.dom.get("C-ALM-LEARN-SUB")
        self.assertEqual(sub["violationPolicy"], "SUBSTITUTE")
        self.assertIn("qwen3.8:latest=gemma3:4b", CM.note(sub, "substitute", "alm"))
        cloud = self.dom.get("openrouter/nvidia/nemotron-3.5-super-vl:free")
        self.assertEqual(CM.note(cloud, "referenceModel", "alm"), "qwen3.8:latest")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_alm_model -v`
Expected: FAIL with `FileNotFoundError` for `models/alm_model.json`.

- [ ] **Step 3: Write the model**

Copy the `definedBy` list of `OBJ-FRUGAL` in `models/coding_model.json` into `OBJ-ALM-FRUGAL` below (the same
GreenComp statement), replacing the `definedBy` shown here only if it differs.

```json
{
 "_note": "The ALM domain (agents of aim-pro-eu/AIM-PRO-AILiteracy) as instances of the core metamodel. A run of their agents is a Workflow in an Activity of type alm_preparation or alm_learning; the Wh limits are demonstration values set after the first measured runs (design/2026-12-04-alm-integration-plan.md, Task 9).",
 "objects": [
  {"_class": "Core::Objective", "id": "OBJ-ALM-FRUGAL", "name": "Keep each agent run within its energy limit", "category": "Green",
   "definedBy": [{"_class": "Core::ExternalRef", "metamodel": "Team policy", "type": "Guideline", "id": "alm-agents/run-limit"}]},
  {"_class": "Core::ActivityType", "id": "alm_preparation", "name": "ALM preparation job", "description": "A job of the ALM authoring side: a Curator syllabus, Evaluator assessments, Teacher or Trainer material.", "serves": ["OBJ-ALM-FRUGAL"]},
  {"_class": "Core::ActivityType", "id": "alm_learning", "name": "ALM learning request", "description": "A learner's question to the ALM agents, or a runtime assessment.", "expectedOutputTokens": 400, "sufficientModel": "REF-SMALL", "serves": ["OBJ-ALM-FRUGAL"]},
  {"_class": "Core::ActivityType", "id": "alm_unspecified", "name": "ALM run without a mode", "description": "A run whose events carry no PREPARATION or LEARNING mode.", "serves": ["OBJ-ALM-FRUGAL"]},
  {"_class": "Core::ObservationRule", "id": "OR-ALM-WITHIN", "condition": "workflow != None and workflow.limitWh != None and workflow.energyWh <= workflow.limitWh", "positive": true,
   "message": "Run {workflow.id} used {workflow.energyWh} Wh, within its limit of {workflow.limitWh} Wh.", "evidences": "OBJ-ALM-FRUGAL", "appliesTo": []},
  {"_class": "Core::ObservationRule", "id": "OR-ALM-OVER", "condition": "workflow != None and workflow.limitWh != None and workflow.energyWh > workflow.limitWh", "positive": false,
   "message": "Run {workflow.id} used {workflow.energyWh} Wh, above its limit of {workflow.limitWh} Wh.", "evidences": "OBJ-ALM-FRUGAL", "appliesTo": []},
  {"_class": "Core::SustainabilityConstraint", "id": "C-ALM-LEARN-WARN", "metricType": "ENERGY", "operator": "LE", "threshold": 2.0, "scope": "WORKFLOW", "violationPolicy": "WARN", "targetType": "alm_learning"},
  {"_class": "Core::SustainabilityConstraint", "id": "C-ALM-LEARN-SUB", "metricType": "ENERGY", "operator": "LE", "threshold": 4.0, "scope": "WORKFLOW", "violationPolicy": "SUBSTITUTE", "targetType": "alm_learning",
   "annotations": [{"_class": "Core::Annotation", "source": "alm", "key": "substitute", "value": "openrouter/*=qwen3.8:latest; qwen3.8:latest=gemma3:4b"}]},
  {"_class": "Core::SustainabilityConstraint", "id": "C-ALM-PREP-WARN", "metricType": "ENERGY", "operator": "LE", "threshold": 20.0, "scope": "WORKFLOW", "violationPolicy": "WARN", "targetType": "alm_preparation"},
  {"_class": "Core::MeasurementInstrument", "id": "MI-ESTIMATE-SCALED", "name": "estimate scaled from a local measurement", "kind": "ESTIMATE", "scopes": ["PROCESS"],
   "method": "Output tokens x the Wh per output token measured here for a local reference model x (active parameters of the cloud model / active parameters of the reference model). Ignores data-centre hardware and PUE."},
  {"_class": "Core::MeasurementInstrument", "id": "MI-ESTIMATE-RETRIEVAL", "name": "estimate for a document retrieval", "kind": "ESTIMATE", "scopes": ["PROCESS"],
   "method": "Duration of the retrieval times an assumed 5 W for the retrieval process."},
  {"_class": "Core::AIModelProfile", "id": "openrouter/nvidia/nemotron-3.5-super-vl:free", "name": "nvidia/nemotron-3.5-super-vl:free (OpenRouter)", "sizeClass": "large", "inferenceMode": "SINGLE",
   "annotations": [{"_class": "Core::Annotation", "source": "alm", "key": "referenceModel", "value": "qwen3.8:latest"}]}
 ]
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_alm_model -v`
Expected: 2 tests OK. If `test_every_object_conforms` lists errors, fix the object it names (wrong enum literal or
missing required feature per `models/core_metamodel.txt`).

---

### Task 2: Price and second-measure by device

**Files:**
- Modify: `grid_hourly.py` (add `_zone_for`, use it in `price()` non-workflow branch)
- Modify: `external_meter.py` (`_calls`)
- Test: `tests/test_alm_device.py`

**Interfaces:**
- Produces: `grid_hourly._zone_for(roots: dict, em: dict, zone: str) -> str | None`. Figures whose `measuredOn` is a
  `CLOUD_VM` device without a zone get no CO2; figures measured on another device are not re-measured by the second
  source.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_alm_device.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import external_meter as XM  # noqa: E402
import grid_hourly as GH  # noqa: E402


def call(cid, device):
    return {"_class": "Core::ModelCall", "id": cid, "returns": {"_class": "Core::Response", "consumption": {
        "_class": "Core::Consumption", "id": cid + "-T", "metrics": [{"_class": "Core::EnergyConsumptionMetric", "id": cid + "-E",
        "value": 0.1, "confidence": "ESTIMATED", "startTime": "2026-12-04T10:00:00.000", "endTime": "2026-12-04T10:00:02.000",
        "measuredOn": device}]}}}


class Device(unittest.TestCase):
    def setUp(self):
        self.roots = {"DeviceContext_0": {"_class": "Core::DeviceContext", "id": "DeviceContext_0", "zone": "FR"},
                      "DC-OPENROUTER": {"_class": "Core::DeviceContext", "id": "DC-OPENROUTER", "deviceType": "CLOUD_VM"},
                      "DC-ZONED": {"_class": "Core::DeviceContext", "id": "DC-ZONED", "deviceType": "CLOUD_VM", "zone": "DE"}}

    def test_zone_of_the_device(self):
        em = lambda d: {"measuredOn": d}
        self.assertEqual(GH._zone_for(self.roots, em("DeviceContext_0"), "FR"), "FR")
        self.assertIsNone(GH._zone_for(self.roots, em("DC-OPENROUTER"), "FR"))
        self.assertEqual(GH._zone_for(self.roots, em("DC-ZONED"), "FR"), "DE")
        self.assertEqual(GH._zone_for(self.roots, em(None), "FR"), "FR")

    def test_second_source_skips_other_devices(self):
        doc = {"objects": [{"_class": "Core::Session", "id": "s", "device": "DeviceContext_0", "activities": [
            {"_class": "Core::Activity", "id": "A1", "calls": [call("c1", "DeviceContext_0"), call("c2", "DC-OPENROUTER")]}]}]}
        self.assertEqual([c["id"] for c, _, _ in XM._calls(doc)], ["c1"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_alm_device -v`
Expected: FAIL: `AttributeError: module 'grid_hourly' has no attribute '_zone_for'`, and `['c1', 'c2'] != ['c1']`.

- [ ] **Step 3: Implement**

In `grid_hourly.py`, add above `def price(`:

```python
def _zone_for(roots, em, zone):
    """The zone whose hourly intensity prices a figure: the zone of the device it was measured on, else the session's.
    None for a cloud device with no zone stated (its data centre is not known, so the figure gets no CO2)."""
    dev = roots.get(em.get("measuredOn"))
    if not dev or dev.get("_class") != "Core::DeviceContext":
        return zone
    if dev.get("zone"):
        return dev["zone"]
    return None if dev.get("deviceType") == "CLOUD_VM" else zone
```

In `price()`, in the `else:` branch (single requests), replace

```python
            a, b = _local(em["startTime"]), _local(em["endTime"])
            hit = hour_value(zone, (a + b) / 2, fallback=not final_only)
```

with

```python
            rzone = _zone_for(roots, em, zone)
            if not rzone:
                continue
            a, b = _local(em["startTime"]), _local(em["endTime"])
            hit = hour_value(rzone, (a + b) / 2, fallback=not final_only)
```

and in the same branch replace `ci = _ci_record(zone, key, h)` with `ci = _ci_record(rzone, key, h)` and, in the
`"source"` string, `h["g"], zone, key[:10]` with `h["g"], rzone, key[:10]`.

In `external_meter.py`, in `_calls()`, replace

```python
        if prim and prim.get("startTime") and prim.get("endTime"):
            out.append((call, prim, wf))
```

with

```python
        if prim and prim.get("startTime") and prim.get("endTime"):
            if prim.get("measuredOn") not in (None, doc["objects"][0].get("device")):
                continue   # run elsewhere (a cloud provider): this machine's power says nothing about it
            out.append((call, prim, wf))
```

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest tests.test_alm_device -v`
Expected: 2 tests OK.

---

### Task 3: Session and run records

**Files:**
- Create: `alm_gateway.py` (records part)
- Create: `tests/alm_fakes.py`
- Test: `tests/test_alm_gateway.py` (records tests)

**Interfaces:**
- Consumes: Task 1 ids.
- Produces (in `alm_gateway`): `ctx` (server module, set by server.py), `DOM`, `DIR` (env `ALM_DATA_DIR` or
  `data/alm`), `class Refused(Exception)` with `.status: int`, `.code: str`; `lock_for(sid) -> threading.Lock`;
  `sid_for(context_id: str) -> str` (`"al" + 8 hex`); `load(sid) -> dict`; `save(doc)`; `validate(doc) -> list[str]`;
  `meta_of(headers: Mapping) -> dict` with keys `run, request, context, mode, agent, label`;
  `session_doc(context_id) -> dict`; `run_workflow(doc, meta) -> (activity, workflow)`;
  `limits(activity) -> list[dict]`; `energy_of(consumption) -> float | None`; `workflow_wh(workflow) -> float`.
- `tests/alm_fakes.py` produces `FakeCtx(wh=0.5)`, `use_fakes(test) -> FakeCtx` (sets `AG.ctx`, a temporary
  `AG.DIR`, a fake `AG._post` returning `reply()`, `AG.require_local` no-op, `AG.openrouter_token` fixed),
  `reply(content="ok", prompt=100, completion=200)`, `HEADERS` (a LEARNING run).

- [ ] **Step 1: Write the fakes and the failing tests**

```python
# tests/alm_fakes.py
"""A fake server context and upstream for the ALM tests: no Ollama, no OpenRouter, no power counters."""
import json
import os
import shutil
import sys
import tempfile
import threading
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alm_gateway as AG  # noqa: E402

HEADERS = {"X-ALM-Run": "run-1", "X-ALM-Request": "req-1", "X-ALM-Context": "ctx-1", "X-ALM-Mode": "LEARNING",
           "X-ALM-Agent": "lesson-explainer"}


class FakeMeter:
    available = True

    def __init__(self, wh):
        self.wh = wh

    def start(self):
        return {}

    def stop(self, run):
        return {"wh": self.wh, "confidence": "MEASURED", "durationS": 2.0, "source": "fake meter", "scope": "test",
                "baselineSubtracted": True}


class FakeCtx:
    OLLAMA = "http://127.0.0.1:11434"

    def __init__(self, wh=0.5):
        self.METER = FakeMeter(wh)
        self.GEN_LOCK = threading.Lock()

    def model_profiles(self):
        return [{"name": "qwen3.8:latest", "parameterSize": "27.3B", "paramsB": 27.3, "sizeClass": "large", "installed": True,
                 "inferenceMode": "STREAMING", "baselineWhPerToken": 0.0005},
                {"name": "gemma3:4b", "parameterSize": "4.3B", "paramsB": 4.3, "sizeClass": "small", "installed": True,
                 "inferenceMode": "STREAMING", "baselineWhPerToken": 0.00016}]

    def device_context(self, zone):
        return {"type": "DeviceContext", "id": "DeviceContext_0", "deviceType": "laptop", "cpuClass": "test", "zone": zone,
                "instruments": ["MI-IOREPORT", "MI-ESTIMATE-MODEL"]}

    def now(self):
        return datetime.now().isoformat(timespec="seconds")

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def reply(content="ok", prompt=100, completion=200):
    return {"id": "chatcmpl-test", "object": "chat.completion", "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}}


def use_fakes(test, wh=0.5):
    """Points alm_gateway at a fake context, a temporary data directory and a fake upstream; restored after the test."""
    saved = {k: getattr(AG, k) for k in ("ctx", "DIR", "_post", "require_local", "openrouter_token")}
    tmp = tempfile.mkdtemp()
    fake = FakeCtx(wh)
    test.posted = []

    def post(url, body, headers, timeout=900):
        test.posted.append((url, body, headers))
        return reply()
    AG.ctx, AG.DIR, AG._post = fake, tmp, post
    AG.require_local = lambda name: None
    AG.openrouter_token = lambda: "test-token"

    def restore():
        for k, v in saved.items():
            setattr(AG, k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    test.addCleanup(restore)
    return fake
```

```python
# tests/test_alm_gateway.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alm_gateway as AG  # noqa: E402
import coremodel as CM  # noqa: E402
from tests.alm_fakes import HEADERS, use_fakes  # noqa: E402


class Records(unittest.TestCase):
    def setUp(self):
        use_fakes(self)

    def test_one_session_per_context(self):
        self.assertEqual(AG.sid_for("ctx-1"), AG.sid_for("ctx-1"))
        self.assertNotEqual(AG.sid_for("ctx-1"), AG.sid_for("ctx-2"))
        doc = AG.session_doc("ctx-1")
        s = CM.session_obj(doc)
        self.assertEqual((s["id"], s["context"], s["zone"]), (AG.sid_for("ctx-1"), "ctx-1", "FR"))
        self.assertEqual(s["objectives"], ["OBJ-ALM-FRUGAL"])

    def test_run_workflow_created_once(self):
        doc = AG.session_doc("ctx-1")
        meta = AG.meta_of(HEADERS)
        act, wf = AG.run_workflow(doc, meta)
        act2, wf2 = AG.run_workflow(doc, meta)
        self.assertIs(act, act2)
        self.assertIs(wf, wf2)
        self.assertEqual(act["type"], "alm_learning")
        self.assertEqual(CM.note(act, "request", "alm"), "req-1")
        self.assertEqual(CM.note(wf, "run", "alm"), "run-1")
        self.assertEqual({c["id"] for c in AG.limits(act)}, {"C-ALM-LEARN-WARN", "C-ALM-LEARN-SUB"})

    def test_mode_missing_is_unspecified(self):
        doc = AG.session_doc("ctx-1")
        act, _ = AG.run_workflow(doc, AG.meta_of(dict(HEADERS, **{"X-ALM-Mode": ""})))
        self.assertEqual(act["type"], "alm_unspecified")

    def test_meta_requires_run_and_context(self):
        with self.assertRaises(AG.Refused) as r:
            AG.meta_of({"X-ALM-Agent": "x"})
        self.assertEqual(r.exception.status, 400)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests.test_alm_gateway -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alm_gateway'`.

- [ ] **Step 3: Implement the records part of `alm_gateway.py`**

```python
"""Gateway for the third domain: the agents of the AIM-PRO ALM prototype (aim-pro-eu/AIM-PRO-AILiteracy).

Their agents reach their models through an OpenAI-compatible endpoint here (/alm/v1/chat/completions). Each call is
checked against the domain's SustainabilityConstraints, forwarded to a local model (measured) or to a free model on
OpenRouter (estimated from tokens), checked again, and recorded as a Core::ModelCall in the Workflow of its run. One
session document per ALM context; the steps, retrievals and reviews of a run come from their event log (alm_events.py).
"""
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime

import coremodel as CM
import external_meter as XM
import gateway as G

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

    def __init__(self, status, message, code):
        super().__init__(message)
        self.status, self.code = status, code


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
        wf = {"_class": "Core::Workflow", "id": "w%d" % (len(CM.all_of(doc, "Core::Workflow")) + 1), "issuedAt": CM.ms(),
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
```

Also add these stubs now, so the fakes can patch them (Task 4 gives them their bodies):

```python
def require_local(name):
    G._require_local(name)


def openrouter_token():
    raise NotImplementedError


def _post(url, body, headers, timeout=900):
    raise NotImplementedError
```

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest tests.test_alm_gateway -v`
Expected: 4 tests OK.

---

### Task 4: The chat-completion endpoint: forward, measure, estimate, record

**Files:**
- Modify: `alm_gateway.py` (replace the three stubs; add the call functions)
- Test: `tests/test_alm_gateway.py` (add class `Calls`)

**Interfaces:**
- Consumes: Task 3.
- Produces: `chat_completion(body: dict, headers: Mapping) -> dict` (the upstream's OpenAI-style response; raises
  `Refused`); `forward(model, body) -> dict`; `call_upstream(model, body) -> (resp, reading | None, started: datetime)`;
  `cloud_estimate(model, resp, seconds) -> dict | None`; `wh_per_token(model) -> float | None`;
  `record_call(doc, wf, meta, model, body, resp, e, started, error=None) -> dict` (the ModelCall);
  `check_before(act, wf, model, max_tokens) -> (model, max_tokens, [(constraint, policy, value, note)], blocked)`;
  `check_after(doc, act, wf, rid)`. Annotations on a ModelCall (source `alm`): `agent`, `route` (`local` |
  `openrouter`), `error`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_alm_gateway.py`, before `if __name__`:

```python
import io  # noqa: E402
import urllib.error  # noqa: E402

CLOUD = "openrouter/nvidia/nemotron-3.5-super-vl:free"


def body(model="qwen3.8:latest", **kw):
    return dict({"model": model, "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "What is a prompt?"}]}, **kw)


def calls_of(doc):
    return CM.all_of(doc, "Core::ModelCall")


class Calls(unittest.TestCase):
    def setUp(self):
        self.fake = use_fakes(self)

    def doc(self):
        return AG.load(AG.sid_for("ctx-1"))

    def test_local_call_measured_and_recorded(self):
        resp = AG.chat_completion(body(), HEADERS)
        self.assertEqual(resp["choices"][0]["message"]["content"], "ok")
        url, sent, _ = self.posted[0]
        self.assertEqual(url, "http://127.0.0.1:11434/v1/chat/completions")
        self.assertEqual(sent["model"], "qwen3.8:latest")
        c = calls_of(self.doc())[0]
        self.assertEqual((c["model"], c["promptTokens"], c["outputTokens"], c["input"]), ("qwen3.8:latest", 100, 200, "What is a prompt?"))
        self.assertEqual(CM.note(c, "agent", "alm"), "lesson-explainer")
        self.assertEqual(CM.note(c, "route", "alm"), "local")
        e = c["returns"]["consumption"]["metrics"][0]
        self.assertEqual((e["value"], e["confidence"], e["measuredOn"]), (0.5, "MEASURED", "DeviceContext_0"))

    def test_cloud_call_estimated_without_content(self):
        prof = AG.DOM.get(CLOUD)
        prof["annotations"].append(CM.annotation("alm", "activeParamsB", "54.6"))
        self.addCleanup(lambda: prof["annotations"].pop())
        AG.chat_completion(body(CLOUD), HEADERS)
        url, sent, headers = self.posted[0]
        self.assertEqual(url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(sent["model"], "nvidia/nemotron-3.5-super-vl:free")
        self.assertEqual(sent["provider"], {"max_price": {"prompt": 0, "completion": 0}})
        self.assertEqual(headers["Authorization"], "Bearer test-token")
        doc = self.doc()
        c = calls_of(doc)[0]
        self.assertNotIn("input", c)
        self.assertNotIn("result", c["returns"])
        e = c["returns"]["consumption"]["metrics"][0]
        self.assertAlmostEqual(e["value"], 200 * 0.0005 * 54.6 / 27.3)
        self.assertEqual((e["confidence"], e["measuredBy"], e["measuredOn"]), ("ESTIMATED", "MI-ESTIMATE-SCALED", "DC-OPENROUTER"))
        self.assertEqual(CM.find(doc, "DC-OPENROUTER")["deviceType"], "CLOUD_VM")

    def test_cloud_call_without_parameter_count_has_tokens_only(self):
        AG.chat_completion(body(CLOUD), HEADERS)
        c = calls_of(self.doc())[0]
        self.assertEqual(c["outputTokens"], 200)
        self.assertEqual(c["returns"]["consumption"]["metrics"], [])

    def test_stream_refused(self):
        with self.assertRaises(AG.Refused) as r:
            AG.chat_completion(body(stream=True), HEADERS)
        self.assertEqual(r.exception.code, "stream")

    def test_upstream_error_recorded_and_passed_back(self):
        def fail(url, b, h, timeout=900):
            raise urllib.error.HTTPError(url, 500, "boom", {}, io.BytesIO(b"model failed"))
        AG._post = fail
        with self.assertRaises(AG.Refused) as r:
            AG.chat_completion(body(), HEADERS)
        self.assertEqual((r.exception.status, r.exception.code), (500, "upstream"))
        c = calls_of(self.doc())[0]
        self.assertNotIn("returns", c)
        self.assertIn("model failed", CM.note(c, "error", "alm"))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests.test_alm_gateway -v`
Expected: the 5 new tests FAIL with `AttributeError: module 'alm_gateway' has no attribute 'chat_completion'`.

- [ ] **Step 3: Implement**

Replace the three stubs of Task 3 with the code below, and append the rest to `alm_gateway.py`:

```python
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
    with urllib.request.urlopen(req, timeout=timeout) as r:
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


def forward(model, body):
    """The chat completion of a local model (Ollama's OpenAI-compatible API) or of a free model on OpenRouter."""
    b = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
    try:
        if is_cloud(model):
            b.update(model=model[len("openrouter/"):], provider={"max_price": {"prompt": 0, "completion": 0}})
            return _post(OPENROUTER + "/chat/completions", b, {"Authorization": "Bearer " + openrouter_token()})
        require_local(model)
        b["model"] = model
        return _post(ctx.OLLAMA + "/v1/chat/completions", b, {})
    except urllib.error.HTTPError as e:
        raise Refused(e.code, e.read().decode("utf-8", "replace")[:500], "upstream")
    except urllib.error.URLError as e:
        raise Refused(502, "upstream unreachable: %s" % e.reason, "upstream")
    except KeyError as e:
        raise Refused(400, str(e.args[0]), "not_local")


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
            finally:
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
    if resp is not None:
        metrics = CM.metrics_for(doc, rid, e, call["purpose"]) if e else []
        if cloud and metrics:
            metrics[0]["measuredOn"] = CLOUD_DEVICE
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        call["returns"] = CM.response(rid + "-T", None if cloud else (msg.get("content") or "")[:4000], metrics)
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
        resp, e, started, failure = None, None, datetime.now(), r
    with lock_for(sid):
        doc = session_doc(meta["context"])
        act, wf = run_workflow(doc, meta)
        call = record_call(doc, wf, meta, model, b, resp, e, started, str(failure) if failure else None)
        for c, policy, value, note in done:
            CM.violation(doc, c["id"], call["id"], "before", policy, value, note)
        check_after(doc, act, wf, call["id"])
        save(doc)
    if failure:
        raise failure
    return resp
```

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest tests.test_alm_gateway -v`
Expected: 9 tests OK.

---

### Task 5: Constraint actions

**Files:**
- Test: `tests/test_alm_constraints.py` (the behaviour is in Task 4's `check_before` / `check_after`; this task proves
  each action and fixes what the tests reveal)

**Interfaces:**
- Consumes: `chat_completion`, `check_before`, `check_after`, `limits` (Tasks 3–4); constraints of Task 1.

- [ ] **Step 1: Write the tests**

```python
# tests/test_alm_constraints.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alm_gateway as AG  # noqa: E402
import coremodel as CM  # noqa: E402
from tests.alm_fakes import HEADERS, use_fakes  # noqa: E402


def body(model="qwen3.8:latest", **kw):
    return dict({"model": model, "messages": [{"role": "user", "content": "q"}]}, **kw)


def extra_constraint(test, c):
    """A constraint the domain model does not have, for the duration of one test."""
    AG.DOM.objects.append(c)
    AG.DOM.by_id[c["id"]] = c
    test.addCleanup(lambda: (AG.DOM.objects.remove(c), AG.DOM.by_id.pop(c["id"])))


class Actions(unittest.TestCase):
    def doc(self):
        return AG.load(AG.sid_for("ctx-1"))

    def violations(self):
        return [(v["constraint"], v["phase"], v["policyApplied"]) for v in CM.session_obj(self.doc())["violations"]]

    def test_warn_then_substitute(self):
        use_fakes(self, wh=4.5)               # one measured call of 4.5 Wh passes both learning limits (2 and 4 Wh)
        AG.chat_completion(body(), HEADERS)
        self.assertEqual(sorted(self.violations()), [("C-ALM-LEARN-SUB", "after", "WARN"), ("C-ALM-LEARN-WARN", "after", "WARN")])
        AG.chat_completion(body(), HEADERS)
        second = CM.all_of(self.doc(), "Core::ModelCall")[1]
        self.assertEqual(second["model"], "gemma3:4b")
        self.assertEqual(self.posted[1][1]["model"], "gemma3:4b")
        before = [v for v in self.violations() if v[1] == "before"]
        self.assertEqual(sorted(before), [("C-ALM-LEARN-SUB", "before", "SUBSTITUTE"), ("C-ALM-LEARN-WARN", "before", "WARN")])
        self.assertEqual(len([v for v in self.violations() if v[1] == "after"]), 2)   # warned once, not on every call

    def test_degrade_caps_tokens(self):
        extra_constraint(self, {"_class": "Core::SustainabilityConstraint", "id": "C-T-DEG", "metricType": "ENERGY", "operator": "LE",
                                "threshold": 0.01, "scope": "WORKFLOW", "violationPolicy": "DEGRADE", "targetType": "alm_learning",
                                "annotations": [CM.annotation("alm", "maxTokens", "50")]})
        use_fakes(self)
        AG.chat_completion(body(max_tokens=800), HEADERS)
        self.assertEqual(self.posted[0][1]["max_tokens"], 50)
        self.assertIn(("C-T-DEG", "before", "DEGRADE"), self.violations())

    def test_block_refuses_and_records(self):
        extra_constraint(self, {"_class": "Core::SustainabilityConstraint", "id": "C-T-BLOCK", "metricType": "ENERGY", "operator": "LE",
                                "threshold": 0.01, "scope": "WORKFLOW", "violationPolicy": "BLOCK", "targetType": "alm_learning"})
        use_fakes(self)
        with self.assertRaises(AG.Refused) as r:
            AG.chat_completion(body(), HEADERS)
        self.assertEqual((r.exception.status, r.exception.code), (403, "sustainability_constraint"))
        self.assertEqual(self.posted, [])
        c = CM.all_of(self.doc(), "Core::ModelCall")[0]
        self.assertNotIn("returns", c)
        self.assertIn(("C-T-BLOCK", "before", "BLOCK"), self.violations())


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests**

Run: `python3 -m unittest tests.test_alm_constraints -v`
Expected: 3 tests OK. If one fails, fix `check_before` / `check_after` in `alm_gateway.py` (not the test), and rerun
`python3 -m unittest discover -s tests -v` so Task 4's tests still pass.

---

### Task 6: Events: steps, retrievals, verdicts, composition

**Files:**
- Create: `alm_events.py`
- Test: `tests/test_alm_events.py`

**Interfaces:**
- Consumes: Task 3/4 (`AG.session_doc`, `AG.run_workflow`, `AG.save`, `AG.lock_for`, `AG.sid_for`, `AG.limits`,
  `AG.workflow_wh`, `AG.DOM`, `AG.validate`, `AG.chat_completion`).
- Produces: `receive(event: dict) -> {"ok": True, "recorded": bool}` (raises `ValueError` for a non-`alm.event/1`
  event). Step ToolCalls: `toolName` `"delegate: <agent>"` with `invokes`, annotations `step`, `role`, `status`,
  `findings`; retrieval ToolCall `toolName` `"search_documents"`, annotations `step`, `documents`. Workflow
  annotations: `intent`, `plan`, `review`, `final`, `findings`, `response`, `error`. ModelCall annotations added:
  `contract`, `role` (`lead`), `providerTokens` (`"<input>/<output>"`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_alm_events.py
import os
import sys
import unittest
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alm_events as AE  # noqa: E402
import alm_gateway as AG  # noqa: E402
import coremodel as CM  # noqa: E402
from tests.alm_fakes import HEADERS, use_fakes  # noqa: E402


def ev(type_, **data):
    return {"schema": "alm.event/1", "event_id": "e-" + type_, "run_id": "run-1", "seq": 0,
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "type": type_,
            "request_id": "req-1", "context_id": "ctx-1", "mode": "LEARNING", "data": data}


def ask(agent):
    AG.chat_completion({"model": "qwen3.8:latest", "messages": [{"role": "user", "content": "q"}]}, dict(HEADERS, **{"X-ALM-Agent": agent}))


class Events(unittest.TestCase):
    def setUp(self):
        use_fakes(self)

    def doc(self):
        return AG.load(AG.sid_for("ctx-1"))

    def test_a_whole_run(self):
        AE.receive(ev("run.started", intent="QUESTION"))
        ask("lead-agent")
        AE.receive(ev("lead.call", contract="LearningPlanDraft", status="ok", prompt_chars=900, duration_ms=60000))
        AE.receive(ev("plan.decided", status="AUTHORIZED", planner="lead", steps=[]))
        AE.receive(ev("retrieval", step_id="s1", k=5, documents=3, duration_ms=1200))
        ask("lesson-explainer")
        AE.receive(ev("step.finished", step_id="s1", agent="lesson-explainer", role="teacher", status="OK", finding_codes=[], duration_ms=60000))
        AE.receive(ev("provider.call", agent="lesson-explainer", model="qwen3.8:latest", status="ok", duration_ms=2000, input_tokens=100, output_tokens=200))
        AE.receive(ev("final.checked", synthesis="pass_through", verdict=None, proposed_kind="ANSWER", response_kind="ANSWER", finding_codes=[]))
        AE.receive(ev("run.finished", response_kind="ANSWER", error_type=None, duration_ms=130000))
        doc = self.doc()
        wf = CM.all_of(doc, "Core::Workflow")[0]
        kinds = [(s["_class"], s.get("toolName") or CM.note(s, "agent", "alm")) for s in wf["steps"]]
        self.assertEqual(kinds, [("Core::ModelCall", "lead-agent"), ("Core::ToolCall", "search_documents"),
                                 ("Core::ModelCall", "lesson-explainer"), ("Core::ToolCall", "delegate: lesson-explainer")])
        lead, retrieval, worker, step = wf["steps"]
        self.assertEqual(CM.note(lead, "contract", "alm"), "LearningPlanDraft")
        self.assertEqual(step["invokes"], [worker["id"]])
        self.assertEqual(CM.note(step, "role", "alm"), "teacher")
        self.assertEqual(CM.note(worker, "providerTokens", "alm"), "100/200")
        self.assertEqual(retrieval["returns"]["consumption"]["metrics"][0]["measuredBy"], "MI-ESTIMATE-RETRIEVAL")
        total = wf["returns"]["consumption"]["metrics"][0]
        self.assertEqual(total["confidence"], "HYBRID")
        self.assertAlmostEqual(total["value"], 1.0 + 5.0 * 1.2 / 3600.0)
        act = CM.activities(doc)[0]
        self.assertEqual([o["by"] for o in act["observations"]], ["OR-ALM-WITHIN"])
        self.assertEqual(AG.validate(doc), [])

    def test_run_without_calls_leaves_no_empty_workflow(self):
        AE.receive(ev("run.started", intent="QUESTION"))
        AE.receive(ev("run.finished", response_kind="CLARIFICATION", error_type=None, duration_ms=10))
        doc = self.doc()
        self.assertEqual(CM.all_of(doc, "Core::Workflow"), [])
        self.assertEqual(AG.validate(doc), [])

    def test_not_an_alm_event(self):
        with self.assertRaises(ValueError):
            AE.receive({"type": "run.started"})

    def test_event_outside_a_context_is_not_recorded(self):
        self.assertEqual(AE.receive(dict(ev("run.started"), context_id=None)), {"ok": True, "recorded": False})


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests.test_alm_events -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alm_events'`.

- [ ] **Step 3: Implement `alm_events.py`**

```python
"""The structure of an ALM run, from the events their agents emit (agent_system/events.py, schema alm.event/1).

The events carry no prompt or answer, only what happened: the lead's calls, each specialist step, each retrieval, the
reviews and the final check. They place the model calls recorded by alm_gateway.py in their steps: a step becomes a
Core::ToolCall "delegate: <agent>" that invokes the model calls its agent made during the step, a retrieval a ToolCall
"search_documents" with an estimated energy, a verdict an Annotation. run.finished composes the run's consumption.
"""
from datetime import datetime, timedelta

import alm_gateway as AG
import coremodel as CM

SCHEMA = "alm.event/1"
RETRIEVAL_WATTS = 5.0


def _local(iso):
    return datetime.fromisoformat(iso).astimezone().replace(tzinfo=None)


def _calls(wf, agent=None):
    return [s for s in wf["steps"] if s["_class"] == "Core::ModelCall" and (agent is None or CM.note(s, "agent", "alm") == agent)]


def _within(call, start, end):
    t = datetime.fromisoformat(call["issuedAt"])
    return start - timedelta(seconds=1) <= t <= end


def run_started(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "intent", d.get("intent"))


def plan_decided(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "plan", d.get("status"))


def lead_call(doc, act, wf, d, t):
    start = t - timedelta(milliseconds=d.get("duration_ms") or 0)
    for c in _calls(wf):
        if CM.note(c, "contract", "alm") is None and _within(c, start, t):
            CM.annotate(c, "alm", "contract", d.get("contract"))
            CM.annotate(c, "alm", "role", "lead")


def retrieval(doc, act, wf, d, t):
    dur = (d.get("duration_ms") or 0) / 1000.0
    e = {"wh": RETRIEVAL_WATTS * dur / 3600.0, "confidence": "ESTIMATED", "durationS": dur, "instrument": "MI-ESTIMATE-RETRIEVAL",
         "scope": "retrieval", "baselineSubtracted": False,
         "source": "retrieval of %s document(s) took %.3f s, at an assumed %.0f W" % (d.get("documents"), dur, RETRIEVAL_WATTS)}
    rid = "%s.%d" % (wf["id"], len(wf["steps"]) + 1)
    step = {"_class": "Core::ToolCall", "id": rid, "issuedAt": CM.ms(t - timedelta(seconds=dur)), "toolName": "search_documents",
            "returns": CM.response(rid + "-T", None, CM.metrics_for(doc, rid, e, "retrieval", end=t))}
    CM.annotate(step, "alm", "step", d.get("step_id"))
    CM.annotate(step, "alm", "documents", d.get("documents"))
    wf["steps"].append(step)


def step_finished(doc, act, wf, d, t):
    start = t - timedelta(milliseconds=d.get("duration_ms") or 0)
    taken = {i for s in wf["steps"] if s["_class"] == "Core::ToolCall" for i in s.get("invokes", [])}
    calls = [c["id"] for c in _calls(wf, d.get("agent")) if c["id"] not in taken and _within(c, start, t)]
    rid = "%s.%d" % (wf["id"], len(wf["steps"]) + 1)
    step = {"_class": "Core::ToolCall", "id": rid, "issuedAt": CM.ms(start), "toolName": "delegate: %s" % d.get("agent"), "invokes": calls}
    for k, v in (("step", d.get("step_id")), ("role", d.get("role")), ("status", d.get("status")),
                 ("findings", ", ".join(d.get("finding_codes") or []))):
        CM.annotate(step, "alm", k, v)
    wf["steps"].append(step)


def provider_call(doc, act, wf, d, t):
    for c in _calls(wf, d.get("agent")):
        if CM.note(c, "providerTokens", "alm") is None:
            CM.annotate(c, "alm", "providerTokens", "%s/%s" % (d.get("input_tokens"), d.get("output_tokens")))
            return


def review(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "review", "%s: %s%s" % (d.get("stage"), d.get("verdict"), " (step %s)" % d["step_id"] if d.get("step_id") else ""))


def final_checked(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "final", "%s, %s, %s" % (d.get("synthesis"), d.get("verdict"), d.get("response_kind")))
    CM.annotate(wf, "alm", "findings", ", ".join(d.get("finding_codes") or []))


def run_finished(doc, act, wf, d, t):
    CM.annotate(wf, "alm", "response", d.get("response_kind"))
    CM.annotate(wf, "alm", "error", d.get("error_type"))
    if not wf["steps"]:
        act["calls"].remove(wf)
        CM.annotate(act, "alm", "emptyRun", CM.note(wf, "run", "alm"))
        return
    wf["returns"] = {"_class": "Core::Response", "result": str(d.get("response_kind") or ""),
                     "consumption": CM.compose(doc, wf["id"], wf["steps"], wf["rules"], None, AG.DOM)}
    lim = [c["threshold"] for c in AG.limits(act)]
    wctx = {"workflow": {"id": wf["id"], "energyWh": round(AG.workflow_wh(wf), 4), "limitWh": min(lim) if lim else None,
                         "modelCalls": len(_calls(wf)), "toolCalls": sum(s["_class"] == "Core::ToolCall" for s in wf["steps"])},
            "type": CM.type_context(act["type"], AG.DOM), "request": None, "event": None}
    for rule, text in CM.apply_rules(CM.session_obj(doc)["objectives"], act["type"], wctx, AG.DOM):
        CM.observe(doc, act, rule, text, about=wf["id"])


HANDLERS = {"run.started": run_started, "plan.decided": plan_decided, "lead.call": lead_call, "retrieval": retrieval,
            "step.finished": step_finished, "provider.call": provider_call, "review": review,
            "final.checked": final_checked, "run.finished": run_finished}


def receive(ev):
    """Applies one event of their log to the session of its context."""
    if not isinstance(ev, dict) or ev.get("schema") != SCHEMA or not ev.get("run_id") or not ev.get("type") or not ev.get("time"):
        raise ValueError("not an alm.event/1 event")
    if not ev.get("context_id"):
        return {"ok": True, "recorded": False}
    meta = {"run": ev["run_id"], "request": ev.get("request_id") or ev["run_id"], "context": ev["context_id"],
            "mode": ev.get("mode"), "label": None}
    handler = HANDLERS.get(ev["type"])
    sid = AG.sid_for(meta["context"])
    with AG.lock_for(sid):
        doc = AG.session_doc(meta["context"])
        act, wf = AG.run_workflow(doc, meta)
        if handler:
            handler(doc, act, wf, ev.get("data") or {}, _local(ev["time"]))
        AG.save(doc)
    return {"ok": True, "recorded": True}
```

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest tests.test_alm_events -v`
Expected: 4 tests OK. The total in `test_a_whole_run` is 2 measured calls of 0.5 Wh plus the retrieval estimate.

---

### Task 7: Report API, server routes and the runs page

**Files:**
- Create: `alm_report.py`, `static/alm.html`
- Modify: `server.py` (imports and wiring at the end of the file, `do_GET`, `do_POST`, records list in `__main__`)
- Modify: `static/common.js:53` (top-bar link)
- Test: `tests/test_alm_report.py`

**Interfaces:**
- Consumes: Tasks 3–6.
- Produces: `alm_report.runs(context: str | None = None) -> list[dict]` (keys `request, run, session, context, type,
  label, started, routes, finished, energyWh, co2g, confidence, violations`);
  `alm_report.run_report(request_id) -> dict` (keys `request, session, context, type, label, runs, violations,
  observations, conformance`; raises `KeyError`). HTTP: `POST /alm/v1/chat/completions`, `GET /alm/v1/models`,
  `POST /api/alm/events`, `GET /api/alm/runs[?context=]`, `GET /api/alm/runs/<request>`; `GET /api/sessions/al…/model`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_alm_report.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alm_report as AR  # noqa: E402
from tests.alm_fakes import use_fakes  # noqa: E402
from tests.test_alm_events import AE, ask, ev  # noqa: E402


class Report(unittest.TestCase):
    def setUp(self):
        use_fakes(self)
        AE.receive(ev("run.started", intent="QUESTION"))
        ask("lesson-explainer")
        AE.receive(ev("run.finished", response_kind="ANSWER", error_type=None, duration_ms=5000))

    def test_runs(self):
        [r] = AR.runs()
        self.assertEqual((r["request"], r["run"], r["type"], r["routes"], r["finished"]), ("req-1", "run-1", "alm_learning", ["local"], True))
        self.assertAlmostEqual(r["energyWh"], 0.5)
        self.assertEqual(AR.runs(context="other"), [])

    def test_run_report(self):
        rep = AR.run_report("req-1")
        self.assertEqual(rep["conformance"], [])
        [run] = rep["runs"]
        self.assertEqual([(s["kind"], s["agent"], s["route"]) for s in run["steps"]], [("ModelCall", "lesson-explainer", "local")])
        with self.assertRaises(KeyError):
            AR.run_report("nope")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tests.test_alm_report -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alm_report'`.

- [ ] **Step 3: Implement `alm_report.py`**

```python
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
```

- [ ] **Step 4: Run tests**

Run: `python3 -m unittest tests.test_alm_report -v`
Expected: 2 tests OK.

- [ ] **Step 5: Wire the server**

In `server.py`, after the line `designer.ctx = sys.modules[__name__]`, add:

```python
import alm_gateway  # noqa: E402  (third domain: the agents of the AIM-PRO ALM prototype)
alm_gateway.ctx = sys.modules[__name__]
import alm_events  # noqa: E402
import alm_report  # noqa: E402
```

In `do_GET`, directly after `path = self.path.split("?")[0]` and `try:`, before `if path == "/api/meta":`, add:

```python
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
```

In the same method, replace

```python
            m = re.match(r"/api/sessions/([\w-]+)(/story|/model)?$", path)
            if m:
                doc = load_doc(m.group(1))
```

with

```python
            m = re.match(r"/api/sessions/([\w-]+)(/story|/model)?$", path)
            if m and m.group(1).startswith("al") and m.group(2) == "/model":
                doc = alm_gateway.load(m.group(1))
                return self.send_json({"doc": doc, "conformance": alm_gateway.validate(doc)})
            if m:
                doc = load_doc(m.group(1))
```

In `do_POST`, directly after `body = self.body()`, add:

```python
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
```

In `if __name__ == "__main__":`, replace

```python
    records = [(os.path.join(DATA, "sessions"), "aimpro"), (designer.DIR, "aimpro"), (gateway.DIR, "coding")]
```

with

```python
    os.makedirs(alm_gateway.DIR, exist_ok=True)
    records = [(os.path.join(DATA, "sessions"), "aimpro"), (designer.DIR, "aimpro"), (gateway.DIR, "coding"), (alm_gateway.DIR, "alm")]
```

In `static/common.js`, line 53, insert `['alm.html', 'ALM agents'], ` after `['coding.html', 'Coding agent'], `.

- [ ] **Step 6: Write `static/alm.html`**

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ALM agents</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<div id="top"></div>
<div class="page">
<div class="pagehead">
  <div><h1>ALM agents</h1>
  <p class="lede">The third domain on the same metamodel: the agents of the AIM-PRO ALM prototype. Each job or learner request is an
  activity; each run of their orchestrator is a workflow of the lead's model calls, the specialist steps that invoke model calls,
  and the retrievals. Local calls are measured; OpenRouter calls are estimated from tokens.</p></div>
</div>
<div class="review">
  <aside>
    <table class="attempts">
      <thead><tr><th>Run</th><th>Models</th><th class="r">Energy</th></tr></thead>
      <tbody id="list"><tr class="empty"><td colspan="3">Loading…</td></tr></tbody>
    </table>
    <p class="small" style="margin-top:16px">Runs are recorded when the ALM copy uses the <code>aimpro-local</code> or
    <code>aimpro-openrouter</code> profile (<code>design/2026-12-04-alm-integration-plan.md</code>).</p>
  </aside>
  <main id="detail"></main>
</div>
</div>

<script src="common.js"></script>
<script>
$('#top').replaceWith(topbar('alm.html'));
const when = t => new Date(t).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' });
const wh = c => c && c.energyWh != null ? fmtWh(c.energyWh) + (c.confidence === 'MEASURED' ? '' : ' (' + c.confidence.toLowerCase() + ')') : '–';

async function show(req) {
  const r = await api('/api/alm/runs/' + encodeURIComponent(req));
  $('#detail').replaceChildren(
    el('h2', {}, (r.label ? r.label + ' · ' : '') + r.type.replace('alm_', '')),
    el('p', { class: 'small' }, 'Request ' + r.request + ' · context ' + r.context + ' · ',
      el('a', { href: 'model.html?session=' + r.session }, 'instance model'),
      r.conformance.length ? el('span', { class: 'bad' }, ' · ' + r.conformance.length + ' conformance error(s)') : ' · conforms'),
    ...r.runs.map(run => el('div', {},
      el('h3', {}, 'Run ' + run.workflow + ': ' + wh(run.total) + (run.total && run.total.co2g != null ? ' · ' + fmtG(run.total.co2g) : '')),
      el('table', {}, el('thead', {}, el('tr', {}, el('th', {}, 'Step'), el('th', {}, 'Agent or tool'), el('th', {}, 'Model'),
          el('th', { class: 'r' }, 'Tokens in/out'), el('th', { class: 'r' }, 'Energy'))),
        el('tbody', {}, run.steps.map(s => el('tr', {},
          el('td', {}, s.id + (s.invokes.length ? ' → ' + s.invokes.join(', ') : '')),
          el('td', {}, s.tool || s.agent || '', s.role ? el('div', { class: 'small' }, s.role) : null, s.error ? el('div', { class: 'small bad' }, s.error) : null),
          el('td', {}, s.model ? s.model + (s.route === 'openrouter' ? ' (OpenRouter)' : '') : ''),
          el('td', { class: 'r' }, s.kind === 'ModelCall' ? s.promptTokens + '/' + s.outputTokens : ''),
          el('td', { class: 'r' }, wh(s.consumption)))))))),
    r.violations.length ? el('div', {}, el('h3', {}, 'Limits'), ...r.violations.map(v =>
      el('div', { class: 'small' }, `${v.constraint}, ${v.phase} ${v.request}: ${v.policyApplied.toLowerCase()}` + (v.note ? ' (' + v.note + ')' : '')))) : null,
    r.observations.length ? el('div', {}, el('h3', {}, 'Observations'), ...r.observations.map(o => el('div', { class: 'small' }, o.text))) : null);
}

(async () => {
  const runs = await api('/api/alm/runs');
  $('#list').replaceChildren(...(runs.length ? runs.map(r => el('tr', { style: 'cursor:pointer', onclick: () => show(r.request) },
    el('td', {}, el('b', {}, r.label || r.type.replace('alm_', '')), el('div', { class: 'small' }, when(r.started) + (r.violations ? ' · ' + r.violations + ' limit event(s)' : ''))),
    el('td', {}, r.routes.join(', ')),
    el('td', { class: 'r' }, r.finished ? wh(r) : 'running'))) : [el('tr', { class: 'empty' }, el('td', { colspan: 3 }, 'No run recorded yet.'))]));
  if (runs.length) show(runs[0].request);
})();
</script>
</body>
</html>
```

Before writing, check that `fmtWh`, `fmtG`, `api`, `el` and `$` exist in `static/common.js`
(`grep -n "function fmtWh\|function fmtG\|function api\|function el" static/common.js`); if `fmtWh` or `fmtG` is
defined only in a page, use the same definition here.

- [ ] **Step 7: Check the routes on a test server**

Run (separate data directory, port 8771, the user's server on 8770 untouched):

```bash
ALM_DATA_DIR=$(mktemp -d) PORT=8771 python3 server.py
```

Then, in another shell:

```bash
curl -s -X POST localhost:8771/api/alm/events -H 'Content-Type: application/json' -d '{"schema":"alm.event/1","event_id":"e1","run_id":"r1","seq":0,"time":"2026-12-04T10:00:00.000+00:00","type":"run.started","request_id":"q1","context_id":"c1","mode":"LEARNING","data":{"intent":"QUESTION"}}'
curl -s -X POST localhost:8771/alm/v1/chat/completions -H 'Content-Type: application/json' -H 'X-ALM-Run: r1' -H 'X-ALM-Request: q1' -H 'X-ALM-Context: c1' -H 'X-ALM-Mode: LEARNING' -H 'X-ALM-Agent: test' -d '{"model":"gemma3:4b","messages":[{"role":"user","content":"Say hi in three words."}],"max_tokens":20}'
curl -s -X POST localhost:8771/api/alm/events -H 'Content-Type: application/json' -d '{"schema":"alm.event/1","event_id":"e2","run_id":"r1","seq":1,"time":"2026-12-04T10:05:00.000+00:00","type":"run.finished","request_id":"q1","context_id":"c1","mode":"LEARNING","data":{"response_kind":"ANSWER","error_type":null,"duration_ms":1000}}'
curl -s localhost:8771/api/alm/runs/q1
curl -s -X POST localhost:8771/alm/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"gemma3:4b","messages":[]}'
```

Expected: an OpenAI-style completion from gemma3:4b; the run report with one `ModelCall` measured (`confidence`
`MEASURED`), `"conformance": []`; the last call answers 400 with code `missing_run`. Open
`http://127.0.0.1:8771/alm.html` in the built-in browser: one run listed, its step table shown, no console errors.
Stop the test server.

- [ ] **Step 8: Run the whole suite**

Run: `python3 -m unittest discover -s tests -v`
Expected: all tests OK (Tasks 1–7).

---

### Task 8: The ALM copy and its bridge

**Files (all in `../alm-aimpro-copy`, their copy):**
- Create: `agent_system/aimpro.py`, `tests/test_aimpro_bridge.py`, `aimpro_profile.sh`
- Modify: `agent_system/events.py`, `agent_system/runtime.py`, `agent_system/orchestrator.py`, `learning/__main__.py`,
  `main.py`, `model.properties`

**Interfaces:**
- Consumes: our endpoints `POST /alm/v1/chat/completions` (headers `X-ALM-Run`, `X-ALM-Request`, `X-ALM-Context`,
  `X-ALM-Mode`, `X-ALM-Agent`, `X-ALM-Label`) and `POST /api/alm/events` (one `alm.event/1` event as JSON).
- Produces: `events.agent` (ContextVar), `events.current() -> dict | None`, `events._tee`; `aimpro.RunHeaders`,
  `aimpro.post_event`, `aimpro.install()`, `aimpro.bind_cli(args)`; profiles `aimpro-local`, `aimpro-openrouter`.
  Env: `ALM_AIMPRO_URL` (default `http://127.0.0.1:8770`), `ALM_AIMPRO_EVENTS=1`, `ALM_AIMPRO_LABEL`,
  `ALM_AIMPRO_KEY` (any non-empty value; our server ignores it).

- [ ] **Step 1: Make the copy and its environment**

```bash
git clone https://github.com/aim-pro-eu/AIM-PRO-AILiteracy.git ../alm-aimpro-copy
```

```bash
cd ../alm-aimpro-copy && git switch -c aimpro-integration && git remote set-url --push origin DISABLED
```

```bash
cd ../alm-aimpro-copy && uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Expected: `git remote -v` shows `DISABLED (push)`; the install ends without error. Record `git rev-parse HEAD` (the
upstream commit the copy starts from) for the README of Task 10.

- [ ] **Step 2: Check their suite passes before any change**

```bash
cd ../alm-aimpro-copy && LANGFUSE_ENABLED=false CREWAI_DISABLE_TELEMETRY=true CREWAI_TRACING_ENABLED=false .venv/bin/python -m unittest discover -q
```

Expected: OK (PostgreSQL variants skipped). Note any failure that exists before our change; those are not ours to fix.

- [ ] **Step 3: Write the failing bridge test**

```python
# tests/test_aimpro_bridge.py
"""The aimpro bridge: headers naming the run and agent on each model call, and every event forwarded."""
import unittest

import httpx

from agent_system import aimpro, events
from agent_system.deadline import RequestDeadline


class Bridge(unittest.TestCase):
    def test_headers_name_run_and_agent(self):
        with events.run(events.MemoryEventLog(), request_id="q1", context_id="c1", mode="LEARNING") as bound:
            token = events.agent.set("lesson-explainer")
            try:
                req = aimpro.RunHeaders(RequestDeadline(30)).on_outbound(
                    httpx.Request("POST", "http://127.0.0.1:8770/alm/v1/chat/completions"))
            finally:
                events.agent.reset(token)
        self.assertEqual(req.headers["X-ALM-Run"], bound.run_id)
        self.assertEqual((req.headers["X-ALM-Request"], req.headers["X-ALM-Context"], req.headers["X-ALM-Mode"],
                          req.headers["X-ALM-Agent"]), ("q1", "c1", "LEARNING", "lesson-explainer"))

    def test_no_run_no_headers(self):
        req = aimpro.RunHeaders(RequestDeadline(30)).on_outbound(httpx.Request("POST", "http://127.0.0.1:8770/alm/v1/chat/completions"))
        self.assertNotIn("X-ALM-Run", req.headers)

    def test_tee_receives_each_event(self):
        got = []
        events._tee = got.append
        try:
            with events.run(events.MemoryEventLog(), request_id="q1", context_id="c1", mode="LEARNING"):
                events.emit("run.started", intent="QUESTION")
        finally:
            events._tee = None
        self.assertEqual([e.type for e in got], ["run.started"])


if __name__ == "__main__":
    unittest.main()
```

Run: `.venv/bin/python -m unittest tests.test_aimpro_bridge -v`
Expected: FAIL with `ImportError: cannot import name 'aimpro'`.

- [ ] **Step 4: Edit `agent_system/events.py`**

After `_run: ContextVar[_Run | None] = ContextVar("alm_event_run", default=None)` add:

```python
# aimpro copy: the agent making a model call, and an optional second receiver of every event.
agent: ContextVar[str | None] = ContextVar("alm_event_agent", default=None)
_tee = None


def current() -> dict | None:
    """Run, request, context and mode of the bound run, and the calling agent (for the aimpro headers)."""
    run = _run.get()
    if run is None:
        return None
    return {"run": run.run_id, "request": run.request_id, "context": run.context_id, "mode": run.mode, "agent": agent.get()}
```

In `emit()`, replace `        run.log.append(event)` with:

```python
        run.log.append(event)
        if _tee is not None:
            _tee(event)
```

- [ ] **Step 5: Write `agent_system/aimpro.py`**

```python
"""aimpro copy only: sends the runs of these agents to the aimpro_prototype server.

Each model call made through an aimpro profile carries X-ALM-* headers naming its run, request, context, mode and
agent; with ALM_AIMPRO_EVENTS=1 every event is also posted to the server. Nothing else of the agents changes.
"""
import os
import urllib.request

import httpx
from crewai.llms.hooks.base import BaseInterceptor

from agent_system import events

URL = os.environ.get("ALM_AIMPRO_URL", "http://127.0.0.1:8770")
HEADERS = {"run": "X-ALM-Run", "request": "X-ALM-Request", "context": "X-ALM-Context", "mode": "X-ALM-Mode", "agent": "X-ALM-Agent"}


class RunHeaders(BaseInterceptor[httpx.Request, httpx.Response]):
    """Adds the X-ALM-* headers, then lets the wrapped interceptor (their RequestDeadline) do its work."""

    def __init__(self, inner):
        self.inner = inner

    def __eq__(self, other):
        return isinstance(other, RunHeaders) and self.inner == other.inner

    def _tag(self, message):
        for key, value in (events.current() or {}).items():
            if value:
                message.headers[HEADERS[key]] = str(value)
        if os.environ.get("ALM_AIMPRO_LABEL"):
            message.headers["X-ALM-Label"] = os.environ["ALM_AIMPRO_LABEL"]
        return message

    def on_outbound(self, message):
        return self.inner.on_outbound(self._tag(message))

    def on_inbound(self, message):
        return self.inner.on_inbound(message)

    async def aon_outbound(self, message):
        return await self.inner.aon_outbound(self._tag(message))

    async def aon_inbound(self, message):
        return await self.inner.aon_inbound(message)


def post_event(event):
    req = urllib.request.Request(URL + "/api/alm/events", data=event.model_dump_json(by_alias=True).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).close()


def install():
    if os.environ.get("ALM_AIMPRO_EVENTS") == "1":
        events._tee = post_event


MODES = {"ask": None, "generate-aimpro": "PREPARATION", "generate-aimpro-syllabus": "PREPARATION"}


def bind_cli(args):
    """A run for a CLI command that does not bind one itself (the generators); `ask` binds its own in the orchestrator."""
    import contextlib
    install()   # the generators do not build the orchestrator, where main.py installs the forwarding
    if args.command not in MODES or MODES[args.command] is None:
        return contextlib.nullcontext()
    log = events.JsonlEventLog(os.environ["ALM_EVENT_LOG"]) if os.environ.get("ALM_EVENT_LOG") else events.MemoryEventLog(strict=False)
    return events.run(log, request_id=getattr(args, "request_id", None), context_id=args.context, mode=MODES[args.command])
```

- [ ] **Step 6: Hook it in**

`agent_system/runtime.py`, in `LLMFactory.__call__`, replace

```python
            interceptor=RequestDeadline(settings.timeout),
```

with

```python
            interceptor=(aimpro.RunHeaders(RequestDeadline(settings.timeout)) if "/alm/v1" in (profile.base_url or "")
                         else RequestDeadline(settings.timeout)),
```

and add `from agent_system import aimpro` to the imports at the top of the file.

`agent_system/runtime.py`, in `CrewAIWorker.run`, replace

```python
        output = agent.kickoff(task, response_format=WorkerOutput)
```

with

```python
        token = events.agent.set(config.name)
        try:
            output = agent.kickoff(task, response_format=WorkerOutput)
        finally:
            events.agent.reset(token)
```

and add `from agent_system import events` to the imports if it is not there.

`agent_system/orchestrator.py`, in `Orchestrator._call`, replace

```python
            output = self.lead.kickoff(prompt, response_format=model)
```

with

```python
            token = events.agent.set(self.lead.role)
            try:
                output = self.lead.kickoff(prompt, response_format=model)
            finally:
                events.agent.reset(token)
```

`main.py`, in the block

```python
    if runtime_environ.get("ALM_EVENT_LOG"):
        from agent_system.events import JsonlEventLog, install_provider_listener
        events_log = JsonlEventLog(runtime_environ["ALM_EVENT_LOG"])
        install_provider_listener()
```

add after `install_provider_listener()`:

```python
        from agent_system import aimpro
        aimpro.install()
```

`learning/__main__.py`, in the `main(argv=None)` that parses the subcommands (the one at line 207 of commit
`7384f35`): find where it dispatches on `args.command` after parsing, and wrap that dispatch in
`with aimpro.bind_cli(args):`, with `from agent_system import aimpro` imported inside `main`. Read the function first;
if the dispatch is a chain of `if args.command == ...: return ...`, indent the whole chain under the `with` block.

`model.properties`, append:

```ini

[profile:aimpro-local]
provider = hosted_vllm
model = qwen3.8:latest
base_url = http://127.0.0.1:8770/alm/v1
api_key_env = ALM_AIMPRO_KEY
stream = false

[profile:aimpro-openrouter]
provider = hosted_vllm
model = openrouter/nvidia/nemotron-3.5-super-vl:free
base_url = http://127.0.0.1:8770/alm/v1
api_key_env = ALM_AIMPRO_KEY
stream = false
```

- [ ] **Step 7: Write `aimpro_profile.sh`**

```bash
#!/bin/sh
# aimpro copy only: point every agent and the lead at one model profile (aimpro-local, aimpro-openrouter, or their openrouter).
set -eu
profile="$1"
cd "$(dirname "$0")"
for f in agents/*.md agents/authoring/*.md control/lead.md; do
  sed -i '' -E "s/^profile: .*/profile: ${profile}/" "$f"
done
grep -h '^profile:' agents/*.md agents/authoring/*.md control/lead.md | sort | uniq -c
```

`chmod +x aimpro_profile.sh`

- [ ] **Step 8: Run the bridge test and their suite**

```bash
cd ../alm-aimpro-copy && .venv/bin/python -m unittest tests.test_aimpro_bridge -v
```

```bash
cd ../alm-aimpro-copy && LANGFUSE_ENABLED=false CREWAI_DISABLE_TELEMETRY=true CREWAI_TRACING_ENABLED=false .venv/bin/python -m unittest discover -q
```

Expected: 3 bridge tests OK; their suite has the same result as in Step 2. If a test of theirs now fails because it
checks `model.properties` or the agent profiles, run it again after `./aimpro_profile.sh openrouter` (their default);
the copy is kept on `openrouter` between runs.

---

### Task 9: Comparison runs and calibration

**Files:**
- Create: `../alm-aimpro-copy/aimpro_runs.sh`
- Modify: `models/alm_model.json` (constraint thresholds; cloud parameter count once confirmed)

**Interfaces:**
- Consumes: Tasks 1–8, the user's server on port 8770 restarted with the new code, the user's OpenRouter token in
  `~/.config/aimpro/openrouter_token`.

- [ ] **Step 1: Prerequisites from the user**

Ask the user to (a) restart their server on 8770 (or approve a restart) so it serves the ALM routes, and (b) put their
OpenRouter token in `~/.config/aimpro/openrouter_token` with `chmod 600`. Do not handle the token. Check only that
the file exists and is mode 600: `stat -f '%Lp' ~/.config/aimpro/openrouter_token` prints `600`.

- [ ] **Step 2: Find the cloud model's active parameters**

Look up the published active-parameter count of `nvidia/nemotron-3.5-super-vl` (its OpenRouter model page and its
model card). Tell the user the figure and its source URL and wait for confirmation. On confirmation, add to its profile
in `models/alm_model.json`:

```json
{"_class": "Core::Annotation", "source": "alm", "key": "activeParamsB", "value": "<the confirmed figure, e.g. 12>"},
{"_class": "Core::Annotation", "source": "alm", "key": "paramSource", "value": "<the source URL>"}
```

and set `"parameterSize"` to the same figure followed by `B`. If no figure is published, add nothing: its calls keep
tokens only, and say so in the final report.

- [ ] **Step 3: Seed a local ALM state**

```bash
cd ../alm-aimpro-copy && .venv/bin/python -m tests.seed --output .aimpro-run/seed
```

Read `.aimpro-run/seed/seed.json` and `tests/seed.py` (constants `AUTH`, `DELIVERY`, `STAFF`, `LEARNER`): note the
store file, policy directory, the LEARNING delivery context and a learner subject, and the authoring context and a staff
subject. If the seed needs Keycloak or PostgreSQL, stop and report.

- [ ] **Step 4: Write `aimpro_runs.sh`**

Fill the four `SEED_*` values from Step 3 (they are paths and ids printed by the seed, not secrets).

```bash
#!/bin/sh
# aimpro copy only: the four comparison runs. Usage: ./aimpro_runs.sh
set -eu
cd "$(dirname "$0")"
DB=.aimpro-run/seed/alm.sqlite          # from seed.json
POLICY=.aimpro-run/seed/policies        # from seed.json
LEARN_CTX=SEED_DELIVERY_CONTEXT; LEARNER=SEED_LEARNER
PREP_CTX=SEED_AUTH_CONTEXT; STAFF=SEED_STAFF
export ALM_AIMPRO_KEY=local ALM_AIMPRO_EVENTS=1 ALM_EVENT_LOG=.aimpro-run/events.jsonl
export LANGFUSE_ENABLED=false CREWAI_DISABLE_TELEMETRY=true CREWAI_TRACING_ENABLED=false
Q="What should I check before I trust an answer from an AI assistant?"
for p in local openrouter; do
  ./aimpro_profile.sh "aimpro-$p"
  ALM_AIMPRO_LABEL="learning question, $p" .venv/bin/python main.py "$Q" --db "$DB" --policy "$POLICY" --subject "$LEARNER" --context "$LEARN_CTX"
  ALM_AIMPRO_LABEL="teaching draft, $p" .venv/bin/python -m learning --db "$DB" --policy "$POLICY" --subject "$STAFF" --context "$PREP_CTX" \
    generate-aimpro examples/scn01/workshop.json --request-id "prep-$p-$(date +%s)"
done
./aimpro_profile.sh openrouter
```

`chmod +x aimpro_runs.sh`

- [ ] **Step 5: Smoke test one local learning run**

Run only the first `ask` of the script by hand (profile `aimpro-local`). Expected: an answer printed; on
`http://127.0.0.1:8770/alm.html` a run labelled "learning question, local" with the lead's and the workers' calls,
`MEASURED`, conforming.

If CrewAI refuses `provider = hosted_vllm` without LiteLLM, change both aimpro profiles to `provider = openai` and
add `allow_paid = true` (our endpoint is local and free; the flag only passes their paid-model check), then retry.
If their structured outputs fail on `qwen3.8:latest`, note the error the run report shows and continue: it is a
finding. If the run report shows calls without `X-ALM-Agent` (agent empty), the contextvar does not reach the HTTP
thread: report it and keep the time-based matching.

- [ ] **Step 6: Run the four comparisons**

Run: `./aimpro_runs.sh`
Expected: four runs on `alm.html`; local ones `MEASURED`, OpenRouter ones `ESTIMATED` (or tokens only, Step 2). A
PREPARATION run that fails for a reason other than the model endpoint (missing source, project format) is reported, not
worked around.

- [ ] **Step 7: Check against their own log**

For each `ask` run (their provider listener is installed only with the orchestrator, so the generator runs have no
`provider.call` events), compare `providerTokens` with our `promptTokens/outputTokens` in
`GET /api/alm/runs/<request>`, and the number of `provider.call` events of that run in `.aimpro-run/events.jsonl` with
the number of our ModelCalls of the run. Expected: equal. Report any difference with its run. For the generator runs,
report the number of ModelCalls recorded.

- [ ] **Step 8: Calibrate the limits**

From the local learning run's total `T` Wh, set in `models/alm_model.json`: `C-ALM-LEARN-WARN` threshold `0.5 × T`,
`C-ALM-LEARN-SUB` threshold `0.8 × T` (rounded to 3 significant digits), and `C-ALM-PREP-WARN` to `0.8 ×` the local
preparation run's total. Update the `_note` to say these are demonstration values derived from runs on 2026-12-04.
Restart the server, run the local learning question once more, and check that its report shows a WARN and a
SUBSTITUTE (a later call on `gemma3:4b`). Then run `python3 -m unittest discover -s tests -v` again; the constraint tests
use their own `wh` values, so update `use_fakes(self, wh=...)` in `test_warn_then_substitute` to a value above the new
substitute threshold if it fails.

---

### Task 10: Documentation

**Files:**
- Modify: `README.md`, `design/2026-12-04-alm-integration-design.md`

- [ ] **Step 1: README**

Add to the domain list:

```markdown
- **The agents of the AIM-PRO ALM prototype** ([aim-pro-eu/AIM-PRO-AILiteracy](https://github.com/aim-pro-eu/AIM-PRO-AILiteracy)).
  A local copy of their repository sends its model calls to `/alm/v1/chat/completions` here and its events to
  `/api/alm/events`; each run becomes a workflow of the lead's calls, the specialist steps and the retrievals.
  Local calls are measured, OpenRouter calls estimated from tokens (`alm.html`, `GET /api/alm/runs`).
```

Add rows to the layout table: `alm_gateway.py`, `alm_events.py`, `alm_report.py` ("The ALM domain: the model
endpoint and constraints / their events / the run report"), and `tests/` ("Tests of the ALM domain:
`python3 -m unittest discover -s tests`"). Add a paragraph under "Running it" that names the copy's path, the upstream
commit recorded in Task 8 Step 1, `aimpro_profile.sh` and `aimpro_runs.sh`, and the token file.

- [ ] **Step 2: Design document**

Update `design/2026-12-04-alm-integration-design.md`: routes are non-streaming (profiles set `stream = false`); the copy
lives at `../alm-aimpro-copy`; the bridge is `agent_system/aimpro.py` plus the hooks of Task 8
Step 6 (including `bind_cli` for the generators); results of Task 9 (what ran, measured vs estimated, the parameter
source or its absence, the calibrated limits); remove the settled open points.

- [ ] **Step 3: Final check**

Run: `python3 -m unittest discover -s tests -v` and check all stored ALM records:
`python3 -c "import os,json,alm_gateway as AG,server; AG.ctx=server; print({f: AG.validate(json.load(open(os.path.join(AG.DIR,f)))) for f in os.listdir(AG.DIR)})"`
Expected: tests OK; every file maps to `[]`.
