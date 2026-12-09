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
