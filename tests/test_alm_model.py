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
