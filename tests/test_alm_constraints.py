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
