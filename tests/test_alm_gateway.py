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

    def active_params(self, value):
        """Set the cloud profile's activeParamsB for one test (None removes it), whatever the model file holds."""
        prof = AG.DOM.get(CLOUD)
        saved = prof["annotations"]
        prof["annotations"] = [a for a in saved if a.get("key") != "activeParamsB"]
        if value is not None:
            prof["annotations"].append(CM.annotation("alm", "activeParamsB", value))
        self.addCleanup(lambda: prof.__setitem__("annotations", saved))

    def test_cloud_call_estimated_without_content(self):
        self.active_params("54.6")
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
        self.active_params(None)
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
        self.assertNotIn("result", c["returns"])
        self.assertEqual(c["returns"]["consumption"]["metrics"][0]["confidence"], "MEASURED")   # the energy was spent
        self.assertIn("model failed", CM.note(c, "error", "alm"))


class FixRound(unittest.TestCase):
    """Failures, ids, privacy and free-only limits (final review)."""

    def setUp(self):
        self.fake = use_fakes(self)

    def doc(self):
        return AG.load(AG.sid_for("ctx-1"))

    def fail_with(self, exc):
        def fail(url, b, h, timeout=900):
            raise exc
        AG._post = fail

    def test_timeout_is_recorded_with_its_energy(self):
        self.fail_with(TimeoutError("timed out"))
        with self.assertRaises(AG.Refused) as r:
            AG.chat_completion(body(), HEADERS)
        self.assertEqual(r.exception.status, 502)
        c = calls_of(self.doc())[0]
        self.assertIn("timed out", CM.note(c, "error", "alm"))
        e = c["returns"]["consumption"]["metrics"][0]
        self.assertEqual((e["value"], e["confidence"]), (0.5, "MEASURED"))
        self.assertNotIn("result", c["returns"])

    def test_non_json_reply_is_recorded(self):
        import json
        self.fail_with(json.JSONDecodeError("Expecting value", "<html>", 0))
        with self.assertRaises(AG.Refused) as r:
            AG.chat_completion(body(), HEADERS)
        self.assertEqual(r.exception.status, 502)
        self.assertEqual(len(calls_of(self.doc())), 1)

    def test_workflow_ids_do_not_repeat_after_removal(self):
        doc = AG.session_doc("ctx-1")
        meta = AG.meta_of(HEADERS)
        act, w1 = AG.run_workflow(doc, meta)
        _, w2 = AG.run_workflow(doc, dict(meta, run="run-2"))
        act["calls"].remove(w1)
        _, w3 = AG.run_workflow(doc, dict(meta, run="run-3"))
        self.assertEqual((w1["id"], w2["id"], w3["id"]), ("w1", "w2", "w3"))

    def test_cloud_error_text_not_stored(self):
        self.fail_with(urllib.error.HTTPError("u", 403, "x", {}, io.BytesIO(
            b'{"error":{"message":"flagged: What is a prompt?","code":403,"type":"moderation"}}')))
        with self.assertRaises(AG.Refused):
            AG.chat_completion(body(CLOUD), HEADERS)
        err = CM.note(calls_of(self.doc())[0], "error", "alm")
        self.assertEqual(err, "upstream 403 moderation")

    def test_cloud_body_drops_plugins_and_refuses_online(self):
        AG.chat_completion(body(CLOUD, plugins=[{"id": "web"}], web_search_options={}), HEADERS)
        sent = self.posted[0][1]
        self.assertNotIn("plugins", sent)
        self.assertNotIn("web_search_options", sent)
        with self.assertRaises(AG.Refused) as r:
            AG.chat_completion(body(CLOUD + ":online"), HEADERS)
        self.assertEqual((r.exception.status, r.exception.code), (400, "not_free"))
        self.assertEqual(len(self.posted), 1)

    def test_substitute_not_installed_is_not_used(self):
        self.fake.METER.wh = 4.5
        AG.chat_completion(body(), HEADERS)
        self.fake.model_profiles = lambda: [p for p in type(self.fake).model_profiles(self.fake) if p["name"] != "gemma3:4b"]
        AG.chat_completion(body(), HEADERS)
        self.assertEqual(self.posted[1][1]["model"], "qwen3.8:latest")
        v = [v for v in CM.session_obj(self.doc())["violations"] if v["constraint"] == "C-ALM-LEARN-SUB" and v["phase"] == "before"][0]
        self.assertEqual(v["policyApplied"], "WARN")
        self.assertIn("not installed", v["note"])


if __name__ == "__main__":
    unittest.main()
