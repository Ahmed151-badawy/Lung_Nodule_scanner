"""apply_expert_rules must use the measured type, multiplicity and stated risk group."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from expert_system.rules import apply_expert_rules


def rules(size, **kw):
    return apply_expert_rules(0, 0.9, {"size_mm": size}, **kw)


class TestRuleInputs(unittest.TestCase):
    def test_subsolid_types(self):
        self.assertIn("every 2 years", rules(10, nodule_type="ground_glass")["follow_up_interval"])
        self.assertEqual(rules(10, nodule_type="part_solid")["follow_up_interval"], "3-6 months")

    def test_multiple_subsolid_small_still_followed_up(self):
        for t in ("ground_glass", "part_solid"):
            self.assertIn("3-6 months", rules(4, nodule_type=t, is_multiple=True)["follow_up_interval"])

    def test_unstated_risk_shows_both_and_is_not_low(self):
        r = rules(4)
        self.assertIn("Low-risk patient: None", r["follow_up_interval"])
        self.assertIn("High-risk patient: Optional 12 months", r["follow_up_interval"])
        self.assertEqual(r["fleischner_details"]["patient_risk"], "Not stated")
        self.assertNotIn("|", rules(12)["recommendation"])       # same advice for both groups

    def test_stated_risk(self):
        self.assertEqual(rules(4, is_high_risk_patient=False)["follow_up_interval"], "None")
        self.assertEqual(rules(4, is_high_risk=True)["follow_up_interval"], "Optional 12 months")


if __name__ == "__main__":
    unittest.main()
