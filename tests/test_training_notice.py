"""Every exported result must say what the model was trained on."""
import json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pydicom

from reports.dicom_sr import create_dicom_sr_report
from reports.lineage import ClinicalLineageTracker, training_data_notice
from reports.pdf_adapter import generate_pdf_report

RESULT = {"prediction": "BENIGN", "confidence": 0.9, "features": {}, "expert_analysis": {}}


class TestTrainingNotice(unittest.TestCase):
    def test_notice_follows_the_installed_weights(self):
        with tempfile.TemporaryDirectory() as d:
            weights = Path(d) / "best_model.pth"
            self.assertIn("simulated", training_data_notice(str(weights)))
            weights.write_bytes(b"x")
            self.assertIn("synthetic drawings", training_data_notice(str(weights)))
            weights.with_suffix(".meta.json").write_text(json.dumps(
                {"data": "LIDC-IDRI via pylidc", "label_definition": "reader ratings"}))
            self.assertIn("LIDC-IDRI", training_data_notice(str(weights)))
            self.assertNotIn("synthetic", training_data_notice(str(weights)))

    def test_api_provenance_carries_notice(self):
        self.assertEqual(ClinicalLineageTracker.generate_provenance_stamp()["training_data"], training_data_notice())

    def test_dicom_sr_carries_notice(self):
        with tempfile.TemporaryDirectory() as d:
            ds = pydicom.dcmread(create_dicom_sr_report(str(Path(d) / "r.dcm"), RESULT))
        self.assertTrue(any(training_data_notice() in i.TextValue for i in ds.ContentSequence))

    def test_pdf_carries_notice(self):
        from reports import pdf_report
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(pdf_report, "Paragraph", wraps=pdf_report.Paragraph) as para:
            self.assertTrue(generate_pdf_report(str(Path(d) / "r.pdf"), RESULT, np.zeros((64, 64, 3), np.uint8)))
        self.assertTrue(any(training_data_notice() in c.args[0] for c in para.call_args_list))

    def test_pdf_uses_nodule_size_score_and_interval(self):
        from types import SimpleNamespace
        from reports.pdf_adapter import PDFAdapter
        res = {**RESULT, "features": {"size_mm": 299.0, "source": "whole_image_otsu"},
               "expert_analysis": {"risk_score": 0.42, "follow_up_interval": "3 months"}}
        region = PDFAdapter._build_regions_list(res)[0]
        self.assertIsNone(region["features"]["size_mm"])       # whole-image size is never reported
        self.assertEqual(region["expert_analysis"]["risk_score"], 0.42)
        self.assertEqual(region["expert_analysis"]["follow_up_interval"], "3 months")
        res["recist"] = SimpleNamespace(equivalent_diameter_mm=18.0)
        self.assertEqual(PDFAdapter._build_regions_list(res)[0]["features"]["size_mm"], 18.0)


if __name__ == "__main__":
    unittest.main()
