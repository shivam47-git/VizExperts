import unittest

import numpy as np

from partcheck.io_utils import clean_mask


class MaskCleaningTest(unittest.TestCase):
    def test_lossless_preserves_tiny_labels(self):
        mask = np.array([[0, 5, 99], [0, 0, 15]], dtype=np.uint8)
        result, audit = clean_mask(mask, [5, 15], False, {"jpeg_tolerance": 2, "mode_window": 3})
        np.testing.assert_array_equal(result, [[0, 5, 0], [0, 0, 15]])
        self.assertEqual(audit["changed_px"], 1)

    def test_jpeg_categorical_filter_and_channel(self):
        mask = np.zeros((17, 17), np.uint8)
        mask[5:12, 5:12] = 11
        mask[1, 1] = 10
        bgr = np.repeat(mask[:, :, None], 3, axis=2)
        result, audit = clean_mask(bgr, [10, 18], True, {"jpeg_tolerance": 2, "mode_window": 3})
        self.assertEqual(result[8, 8], 10)
        self.assertEqual(result[1, 1], 0)
        self.assertEqual(audit["channel"], "equal_BGR")
        self.assertGreater(audit["snap_changed_px"], 0)
        self.assertGreater(audit["mode_changed_px"], 0)

    def test_uint16_mask(self):
        mask = np.array([[0, 300], [0, 600]], dtype=np.uint16)
        result, _ = clean_mask(mask, [300, 600], False, {"jpeg_tolerance": 2, "mode_window": 3})
        np.testing.assert_array_equal(result, mask)
