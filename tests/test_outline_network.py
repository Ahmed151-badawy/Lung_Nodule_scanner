"""The shipped outline network on synthetic slices. Accuracy on real CT is measured by scripts/train_segmenter.py."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np

from preprocessing.nodule_segmenter import AnatomicalNoduleSegmenter
from preprocessing.nodule_unet import crop_patch_2d, load_outline_model, to_slice, PATCH_MM, PATCH_PX
from tests import test_segmenter as ts

SP, make_slice, scan_like = ts.SP, ts.make_slice, ts.TestSegmenter.scan_like


class TestPatchGeometry(unittest.TestCase):
    def test_to_slice_inverts_the_crop(self):
        yy, xx = np.mgrid[:200, :240].astype(np.float32)
        blob = np.exp(-((xx - 130) ** 2 + (yy - 90) ** 2) / 200)
        for center in ((128.0, 92.0), (127.3, 88.6)):
            patch = crop_patch_2d(blob, center, (0.7, 0.8), PATCH_MM, PATCH_PX, 0.0)
            back = to_slice(patch, center, (0.7, 0.8), blob.shape)
            self.assertLess(float(np.abs(back - blob)[60:120, 100:160].max()), 0.02)


@unittest.skipIf(load_outline_model() is None, "outline weights not installed")
class TestOutlineNetwork(unittest.TestCase):
    def setUp(self):
        self.seg = AnatomicalNoduleSegmenter(outline_model=load_outline_model())

    def outline(self, hu, seed=(160, 230)):
        return self.seg.segment_candidate_roi(hu, seed_point=seed, spacing_mm=SP)

    def test_measures_solid_nodules(self):
        for radius in (4, 6, 12):
            hu = scan_like(make_slice(nodule_r=radius), 1.0, 20)
            r = self.seg.measure_recist_11(self.outline(hu), hu, SP)
            with self.subTest(radius=radius):
                self.assertEqual(self.seg.method, "network")
                self.assertAlmostEqual(r.longest_diameter_mm, 2 * radius * SP[0], delta=2.0)
                self.assertEqual(r.attenuation_type, "solid")

    def test_touching_vessel_is_left_out(self):
        hu = scan_like(make_slice(nodule_r=7, extra=lambda s: cv2.line(s, (160, 230), (215, 300), 40.0, 4)), 1.0, 20)
        network = self.seg.measure_recist_11(self.outline(hu), hu, SP).longest_diameter_mm
        self.assertAlmostEqual(network, 10.5, delta=3.0)

    def test_no_outline_without_a_nodule(self):
        self.assertEqual(int(self.outline(scan_like(make_slice(nodule_r=0), 1.0, 40)).sum()), 0)   # empty lung
        self.assertEqual(int(self.outline(make_slice(), seed=(200, 330)).sum()), 0)                # away from it
        self.assertEqual(int(self.outline(scan_like(make_slice(), 1.0, 20), seed=(256, 330)).sum()), 0)   # chest wall

    def test_mass_is_rejected(self):
        self.assertEqual(int(self.outline(make_slice(nodule_r=55)).sum()), 0)

    def test_unseeded_candidate_is_outlined_by_the_network(self):
        hu = scan_like(make_slice(), 1.0, 20)
        r = self.seg.measure_recist_11(self.outline(hu, seed=None), hu, SP)
        self.assertAlmostEqual(r.longest_diameter_mm, 18.0, delta=2.0)

    def test_without_weights_the_threshold_is_used(self):
        seg = AnatomicalNoduleSegmenter(outline_model=None)
        self.assertGreater(int(seg.segment_candidate_roi(make_slice(), seed_point=(160, 230), spacing_mm=SP).sum()), 0)
        self.assertEqual(seg.method, "threshold")


if __name__ == "__main__":
    unittest.main()
