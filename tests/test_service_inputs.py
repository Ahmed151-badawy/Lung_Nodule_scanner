"""/predict must read real HU from DICOM, agree between DICOM and PNG, and gate on modality."""
import io, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
from fastapi.testclient import TestClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from service.app import app
from tests.test_segmenter import make_slice
from utils.image_utils import apply_lung_window


def dicom_bytes(hu, modality="CT", intercept=-1024):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    d = FileDataset("x", {}, file_meta=meta, preamble=b"\0" * 128)
    d.SOPClassUID, d.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    d.Modality, d.PatientID = modality, "SYNTHETIC"
    d.Rows, d.Columns = hu.shape
    d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
    d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 1
    d.RescaleSlope, d.RescaleIntercept, d.PixelSpacing = 1, intercept, [0.75, 0.75]
    d.PixelData = np.round(hu - intercept).astype(np.int16).tobytes()
    buf = io.BytesIO()
    d.save_as(buf)
    return buf.getvalue()


class TestServiceInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = TestClient(app)
        cls.client = cls.ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)

    def predict(self, data, name="a.dcm", **form):
        return self.client.post("/predict", files={"file": (name, data)}, data={"seed_x": 160, "seed_y": 230, **form})

    def test_ct_dicom_accepted_for_common_intercepts(self):
        for intercept in (0, -1024):
            r = self.predict(dicom_bytes(make_slice(), intercept=intercept))
            self.assertEqual(r.status_code, 200, r.text)
            self.assertAlmostEqual(r.json()["recist_measurements"]["longest_diameter_mm"], 18.0, delta=2.0)

    def test_png_and_dicom_scores_agree(self):
        hu = np.clip(make_slice(), -1350, 150)          # range the lung window can represent
        png = cv2.imencode(".png", apply_lung_window(hu))[1].tobytes()
        a = self.predict(dicom_bytes(hu)).json()
        b = self.predict(png, "a.png", pixel_spacing_row=0.75, pixel_spacing_col=0.75).json()
        self.assertAlmostEqual(a["calibrated_probability"], b["calibrated_probability"], delta=0.03)

    def test_non_ct_dicom_rejected(self):
        r = self.predict(dicom_bytes(make_slice(), modality="MR"))
        self.assertEqual(r.status_code, 422)
        self.assertIn("modality", r.text)

    def test_nodule_type_count_and_risk_reach_the_guideline(self):
        ggn = make_slice(extra=lambda s: cv2.circle(s, (160, 230), 12, -600.0, -1), nodule_r=0)
        j = self.predict(dicom_bytes(ggn)).json()
        self.assertEqual(j["recist_measurements"]["attenuation_type"], "ground_glass")
        self.assertIn("5 years", j["expert_guidelines"]["actionable_recommendation"])
        j = self.predict(dicom_bytes(make_slice()), nodule_count=3).json()
        self.assertIn("Multiple", j["expert_guidelines"]["category_tier"])
        small = dicom_bytes(make_slice(nodule_r=3))
        self.assertIn("High-risk patient", self.predict(small).json()["expert_guidelines"]["surveillance_interval"])
        self.assertEqual(self.predict(small, is_high_risk_patient="false").json()["expert_guidelines"]["surveillance_interval"], "None")


if __name__ == "__main__":
    unittest.main()
