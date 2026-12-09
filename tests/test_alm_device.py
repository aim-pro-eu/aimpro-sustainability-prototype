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
