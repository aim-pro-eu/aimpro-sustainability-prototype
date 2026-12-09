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

    def test_lead_call_does_not_claim_a_specialist_call(self):
        AE.receive(ev("run.started", intent="QUESTION"))
        ask("lesson-explainer")
        AE.receive(ev("step.finished", step_id="s1", agent="lesson-explainer", role="teacher", status="OK", finding_codes=[], duration_ms=60000))
        ask("lead-agent")
        AE.receive(ev("lead.call", contract="LearningPlanDraft", status="ok", prompt_chars=900, duration_ms=60000))
        wf = CM.all_of(self.doc(), "Core::Workflow")[0]
        worker, lead = [s for s in wf["steps"] if s["_class"] == "Core::ModelCall"]
        self.assertEqual(CM.note(worker, "agent", "alm"), "lesson-explainer")
        self.assertIsNone(CM.note(worker, "contract", "alm"))
        self.assertIsNone(CM.note(worker, "role", "alm"))
        self.assertEqual(CM.note(lead, "agent", "alm"), "lead-agent")
        self.assertEqual(CM.note(lead, "contract", "alm"), "LearningPlanDraft")
        self.assertEqual(CM.note(lead, "role", "alm"), "lead")

    def test_run_without_calls_leaves_no_empty_workflow(self):
        AE.receive(ev("run.started", intent="QUESTION"))
        AE.receive(ev("run.finished", response_kind="CLARIFICATION", error_type=None, duration_ms=10))
        doc = self.doc()
        self.assertEqual(CM.all_of(doc, "Core::Workflow"), [])
        self.assertEqual(AG.validate(doc), [])

    def test_not_an_alm_event(self):
        with self.assertRaises(ValueError):
            AE.receive({"type": "run.started"})
        with self.assertRaises(ValueError):
            AE.receive(dict(ev("run.started"), data=["not", "a", "dict"]))

    def test_event_outside_a_context_is_not_recorded(self):
        self.assertEqual(AE.receive(dict(ev("run.started"), context_id=None)), {"ok": True, "recorded": False})


if __name__ == "__main__":
    unittest.main()
