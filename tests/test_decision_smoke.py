import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from run import main

PROJECT = Path(__file__).resolve().parents[1]


def make_fixture(folder: Path) -> None:
    """Create a same-view positive, synthetic removal, and one hidden stencil."""
    folder.mkdir(parents=True, exist_ok=True)
    labels = np.zeros((240, 320), np.uint8)
    cad = np.zeros((*labels.shape, 3), np.uint8)
    real = np.full_like(cad, 180)
    cv2.rectangle(cad, (49, 44), (269, 196), (139, 69, 33), -1)
    cv2.rectangle(real, (49, 44), (269, 196), (105, 107, 110), -1)
    for stencil, center in enumerate(((104, 105), (211, 149)), 1):
        cv2.circle(labels, center, 15, stencil, -1)
        cv2.circle(cad, center, 15, (40, 165, 225), -1)
        cv2.circle(real, center, 15, (205, 208, 219), -1)
        cv2.line(real, (center[0]-7, center[1]), (center[0]+7, center[1]), (80, 80, 80), 2)
    edited = real.copy()
    cv2.circle(edited, (211, 149), 18, (105, 107, 110), -1)
    for name, raster in (("BG_00.png", real), ("BG_00_TestImage.png", edited),
                         ("FG_00.png", cad), ("Mask_00_00.bmp", labels)):
        if not cv2.imwrite(str(folder / name), raster):
            raise RuntimeError(f"could not write fixture {name}")
    parts = [{"NodeId": i, "Name": f"fixture part {i}", "StencilValue": i} for i in range(1, 4)]
    (folder / "0000.json").write_text(json.dumps({"Mask_00_00.bmp": parts}), encoding="utf-8")


class PipelineSmokeTest(unittest.TestCase):
    def test_full_pipeline_and_batch_failure(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "data"
            out = Path(tmp) / "out"
            make_fixture(base / "front")
            (base / "incomplete").mkdir()
            (base / "incomplete" / "Only_Real.png").touch()
            self.assertEqual(main(["--data", str(base), "--out", str(out)]), 1)
            batch = json.loads((out / "batch.json").read_text())
            self.assertEqual(len(batch["failed"]), 1)
            self.assertEqual(len(batch["completed"]), 2)
            for case in batch["completed"]:
                name = case["case"]
                folder = out / name
                report = json.loads((folder / f"report_{name}.json").read_text())
                edited = "TestImage" in name
                self.assertEqual(report["counts"]["ABSENT"], int(edited))
                self.assertEqual(report["counts"]["PRESENT"], 2-int(edited))
                self.assertEqual(report["counts"]["NOT_VERIFIABLE"], 1)
                self.assertEqual(report["parts"][2]["reason"], "no_visible_pixels")
                self.assertTrue((folder / f"report_{name}.csv").is_file())
                self.assertIsNotNone(cv2.imread(str(folder / f"summary_{name}.png")))
                self.assertIsNotNone(cv2.imread(str(folder / "debug" / "alignment.png")))

    @unittest.skipUnless(os.getenv("PARTCHECK_SAMPLE_DATA"), "set PARTCHECK_SAMPLE_DATA to run supplied cases")
    def test_supplied_data_smoke(self):
        with TemporaryDirectory() as tmp:
            data = os.environ["PARTCHECK_SAMPLE_DATA"]
            subprocess.run([sys.executable, str(PROJECT / "run.py"), "--data", data, "--out", tmp], check=True)
            out = Path(tmp)
            results = json.loads((out / "batch.json").read_text())
            self.assertTrue(results["completed"])
            for case in results["completed"]:
                name = case["case"]
                report = json.loads((out / name / f"report_{name}.json").read_text())
                self.assertEqual(sum(report["counts"].values()), len(report["parts"]))
