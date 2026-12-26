import json
import unittest
from pathlib import Path

from lora_router import Router, decision, fit, research, simple


class Tests(unittest.TestCase):
    def test_simple(self):
        for x, want in ((0, "full"), (0.15, "anchor"), (0.4, "base")):
            self.assertEqual(simple(x, 0.15, 0.4), want)
            out = Router().choose("A", "B", x, 0.15, 0.4)
            self.assertEqual(out[:3], (want, "A" if want == "base" else "B", want == "anchor"))

    def test_invalid(self):
        for x in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                simple(x, 0.15, 0.4)
        with self.assertRaises(ValueError):
            simple(0, 0.4, 0.2)

    def test_research(self):
        data = json.loads(
            (Path(__file__).resolve().parents[1] / "calibration.example.json").read_text()
        )
        policy = fit(data)
        for row in data:
            name = research(row, policy)
            self.assertEqual(name, row["expected"])
            self.assertEqual(
                name, decision(row["low"], 0, 1, json.dumps({"features": row, "policy": policy}))
            )
        with self.assertRaises(ValueError):
            fit([*data, dict(data[0], split="test")])
        with self.assertRaises(ValueError):
            fit(data[:1])
        with self.assertRaises(ValueError):
            research({"low": 0.2}, policy)
