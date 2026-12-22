"""GUI smoke test: builds the real window and exercises seed / pan / zoom / validation.
Skipped automatically when there is no display (CI) or Tk is unavailable."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# One interpreter for all tests: on Windows, repeatedly creating tk.Tk() can fail at random
# while reading the Tcl/Tk library files ("Can't find a usable init.tcl").
SHARED_ROOT = None
for _ in range(3):
    try:
        import tkinter as tk
        SHARED_ROOT = tk.Tk()
        SHARED_ROOT.withdraw()
        break
    except Exception:
        pass
HAVE_DISPLAY = SHARED_ROOT is not None


@unittest.skipUnless(HAVE_DISPLAY, "needs a display")
class TestGuiSmoke(unittest.TestCase):
    def setUp(self):
        import cv2, tkinter as tk
        import gui
        from tests.test_segmenter import make_slice
        from utils.image_utils import apply_lung_window
        self.root = tk.Toplevel(SHARED_ROOT)
        self.root.geometry("1280x800+0+0")
        self.app = gui.NoduleWorkstation(self.root)
        hu = make_slice()                                 # body, lungs and one 18 mm nodule
        self.app.current_image = cv2.cvtColor(apply_lung_window(hu), cv2.COLOR_GRAY2BGR)
        self.app.current_image_path = "x.dcm"
        self.app.image_metadata = {"pixel_spacing": (0.75, 0.75), "hu_slice": hu}
        self.app.viewer.set_spacing((0.75, 0.75))
        self.app.viewer.set_image(self.app.current_image)
        self.root.update()

    def tearDown(self):
        self.root.destroy()

    def test_click_sets_seed_and_drag_does_not(self):
        v = self.app.viewer
        cx, cy = v._to_canvas(160.5, 230.5)
        v.event_generate("<ButtonPress-1>", x=round(cx), y=round(cy))
        v.event_generate("<ButtonRelease-1>", x=round(cx), y=round(cy))
        self.root.update()
        self.assertEqual(self.app.seed, (160, 230))
        v.event_generate("<ButtonPress-1>", x=300, y=300)
        v.event_generate("<B1-Motion>", x=350, y=340)
        v.event_generate("<ButtonRelease-1>", x=350, y=340)
        self.root.update()
        self.assertEqual(self.app.seed, (160, 230))      # a pan must not move the seed
        self.app._clear_seed()
        self.assertIsNone(self.app.seed)

    def test_brock_inputs_validation(self):
        a = self.app
        self.assertEqual(a._read_risk_inputs(), {})
        a.var_age.set("64"); a.var_sex.set("Female"); a.var_lobe.set("Upper")
        self.assertEqual(a._read_risk_inputs()["age"], 64)
        a.var_age.set("7")
        self.assertEqual(a._read_risk_inputs(), {})        # implausible age -> Brock not computed

    def _run(self):
        """Run the analysis on this thread; returns the error dialog text, if any."""
        from unittest import mock

        class SyncThread:
            def __init__(self, target, daemon=None): self.target = target
            def start(self): self.target()

        with mock.patch("gui.threading.Thread", SyncThread), mock.patch("gui.messagebox.showerror") as err:
            self.app.run_analysis()
            self.root.update()
        return err.call_args[0][1] if err.called else None

    def test_analysis_passes_risk_and_count_to_guideline(self):
        self.app._set_seed(160, 230)
        self.app.var_count.set("3"); self.app.var_risk.set("High")
        self.assertIsNone(self._run())
        d = self.app.analysis_result["expert_analysis"]["fleischner_details"]
        self.assertIn("Multiple", d["tier"])
        self.assertEqual(d["patient_risk"], "High")

    def test_quality_gate_blocks_non_ct_and_air(self):
        self.app.image_metadata["modality"] = "MR"
        self.assertIn("modality", self._run())
        self.assertIsNone(self.app.analysis_result)
        self.app.image_metadata["modality"] = "CT"
        self.app.image_metadata["hu_slice"][:] = -1000.0
        self.assertIn("quality check", self._run())

    def test_left_panel_fits(self):
        a = self.app
        self.root.update()
        self.assertLessEqual(a.chip_risk.winfo_rooty() + a.chip_risk.winfo_height(), a.btn_run.winfo_rooty())

    def test_saliency_blocked_before_analysis(self):
        self.app._set_view_mode("saliency")
        self.assertEqual(self.app.view_mode, "ct")


if __name__ == "__main__":
    unittest.main()
