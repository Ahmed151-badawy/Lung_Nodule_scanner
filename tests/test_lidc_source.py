"""Archive access is tested against a fake bucket: no network, no pylidc."""
import sys, unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import io
import numpy as np
import pydicom

from data.lidc_source import ArchiveSlices, nearest_slice
from tests.test_service_inputs import dicom_bytes


def slice_file(z, instance, value, series="1.2.3", comment=""):
    ds = pydicom.dcmread(io.BytesIO(dicom_bytes(np.full((32, 32), value, np.float32))))
    ds.ImagePositionPatient, ds.InstanceNumber, ds.SeriesInstanceUID = [0, 0, z], instance, series
    if comment:
        ds.ImageComments = comment                    # (0020,4000) sorts after the position
        ds.AdditionalPatientHistory = comment         # (0010,21B0) sorts before it
    buf = io.BytesIO()
    ds.save_as(buf)
    return buf.getvalue()


class FakeArchive(ArchiveSlices):
    def __init__(self, files, page=2):
        self.files, self.page = files, page
        self.series, self.pool = {"1.2.3": ("bucket", "uuid")}, ThreadPoolExecutor(4)
        self.full_downloads = []

    def _get(self, url, params=None, headers=None):
        if params is not None:                        # paged bucket listing
            names = sorted(self.files)
            start = int(params.get("continuation-token", 0))
            keys = "".join(f"<Contents><Key>uuid/{n}</Key></Contents>" for n in names[start:start + self.page])
            more = f"<NextContinuationToken>{start + self.page}</NextContinuationToken>" if start + self.page < len(names) else ""
            return f'<R xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{keys}{more}</R>'.encode()
        name = unquote(url.rsplit("/", 1)[1])
        if headers:
            return self.files[name][:int(headers["Range"].rsplit("-", 1)[1]) + 1]
        self.full_downloads.append(name)
        return self.files[name]


SCAN = SimpleNamespace(series_instance_uid="1.2.3", pixel_spacing=0.75)


class TestArchiveSlices(unittest.TestCase):
    def test_downloads_only_the_requested_slices(self):
        files = {f"{i}.dcm": slice_file(z, i, 10 * i) for i, z in enumerate((5.0, -2.5, 0.0, 2.5, 7.5))}
        a = FakeArchive(files)
        out = a.load(SCAN, [2.5, -2.5])
        self.assertTrue((out[2.5] == 30).all() and (out[-2.5] == 10).all())
        self.assertEqual(sorted(a.full_downloads), ["1.dcm", "3.dcm"])

    def test_long_header_is_read_further(self):
        a = FakeArchive({"0.dcm": slice_file(1.0, 1, 7, comment="x" * 9000)})
        self.assertTrue((a.load(SCAN, [1.0])[1.0] == 7).all())

    def test_wrong_series_or_spacing_is_refused(self):
        with self.assertRaisesRegex(ValueError, "another series"):
            FakeArchive({"0.dcm": slice_file(1.0, 1, 7, series="9.9")}).load(SCAN, [1.0])
        with self.assertRaisesRegex(ValueError, "spacing"):
            FakeArchive({"0.dcm": slice_file(1.0, 1, 7)}).load(
                SimpleNamespace(series_instance_uid="1.2.3", pixel_spacing=0.6), [1.0])

    def test_nearest_slice(self):
        pos = [(1.0, 9, "late"), (1.0, 2, "early"), (3.5, 1, "far")]
        self.assertEqual(nearest_slice(pos, 1.001), "early")     # duplicate position: lower instance number
        with self.assertRaises(LookupError):
            nearest_slice(pos, 2.2)


if __name__ == "__main__":
    unittest.main()
