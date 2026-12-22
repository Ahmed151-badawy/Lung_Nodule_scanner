"""apply_expert_rules must use the measured type, multiplicity and stated risk group."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from expert_system.rules import FleischnerSocietyGuidelines2017, apply_expert_rules


def rules(size, **kw):
    return apply_expert_rules(0, 0.9, {"size_mm": size}, **kw)


class TestRuleInputs(unittest.TestCase):
    def test_subsolid_types(self):
        self.assertIn("every 2 years", rules(10, nodule_type="ground_glass")["follow_up_interval"])
        self.assertEqual(rules(10, nodule_type="part_solid")["follow_up_interval"],
                         "3-6 months, then annually for 5 years if solid component < 6 mm")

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

    # Fleischner 2017 table (MacMahon et al., Radiology 2017;284:228-243):
    # type, multiple, high risk (None = either), size in mm -> interval
    TABLE = [
        ("solid", False, False, 5, "None"),
        ("solid", False, True, 5, "Optional 12 months"),
        ("solid", False, False, 7, "6-12 months, then consider 18-24 months"),
        ("solid", False, True, 7, "6-12 months, then 18-24 months"),
        ("solid", False, None, 9, "3 months / PET-CT / Biopsy consideration"),
        ("solid", True, False, 5, "None"),
        ("solid", True, True, 5, "Optional 12 months"),
        ("solid", True, False, 7, "3-6 months, then consider 18-24 months"),
        ("solid", True, True, 7, "3-6 months, then 18-24 months"),
        ("solid", True, False, 9, "3-6 months, then consider 18-24 months"),
        ("solid", True, True, 9, "3-6 months, then 18-24 months"),
        ("ground_glass", False, None, 5, "None"),
        ("ground_glass", False, None, 6, "6-12 months, then every 2 years"),
        ("part_solid", False, None, 5, "None"),
        ("part_solid", False, None, 6, "3-6 months, then annually for 5 years if solid component < 6 mm"),
        ("ground_glass", True, None, 5, "3-6 months, then consider 2 and 4 years"),
        ("part_solid", True, None, 5, "3-6 months, then consider 2 and 4 years"),
        ("ground_glass", True, None, 6, "3-6 months"),
        ("part_solid", True, None, 6, "3-6 months"),
    ]

    def test_every_guideline_table_cell(self):
        for kind, multiple, high, size, expected in self.TABLE:
            for risk in ((False, True) if high is None else (high,)):
                with self.subTest(kind=kind, multiple=multiple, high=risk, size=size):
                    r = FleischnerSocietyGuidelines2017.evaluate(size, multiple, risk, kind)
                    self.assertEqual(r["follow_up_interval"], expected)

    def test_size_is_rounded_to_nearest_mm(self):
        tier = lambda mm: FleischnerSocietyGuidelines2017.evaluate(mm)["tier"]
        self.assertEqual([tier(x) for x in (5.4, 5.5, 8.4, 8.5)], ["< 6 mm", "6-8 mm", "6-8 mm", "> 8 mm"])
        self.assertEqual(FleischnerSocietyGuidelines2017.evaluate(5.5)["size_mm"], 5.5)   # reported as measured


if __name__ == "__main__":
    unittest.main()
