from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from partcheck.io_utils import discover


class DiscoveryTest(unittest.TestCase):
    def test_recursive_official_and_upload_bundles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            for name in ("A_Real.jpeg", "A_CAD.png", "A_Mask.png", "A_PartNamesToPixelMap.json",
                         "B_Real.jpeg", "nested/1796751173317_BG_00.png",
                         "nested/1796751173317_BG_00_TestImage2.png", "nested/1796751173317_FG_00.png",
                         "nested/1796751173317_Mask_00_00.bmp", "nested/1796751173317_0000.json"):
                (root / name).touch()
            cases = {case.key: case for case in discover(root)}
            self.assertEqual(set(cases), {"a", "b", "1796751173317"})
            self.assertEqual(len(cases["1796751173317"].inputs()[3]), 2)
            self.assertEqual(len(cases["a"].inputs()[3]), 1)
            with self.assertRaisesRegex(ValueError, "missing roles: cad, mask, parts"):
                cases["b"].inputs()

    def test_loose_test_alias(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("BG_00.png", "FG_00.png", "Mask_00_00.jpg", "0000_1.json", "_TestImage4.png"):
                (root / name).touch()
            [case] = discover(root)
            self.assertEqual(len(case.inputs()[3]), 2)
