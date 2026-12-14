import tempfile
import unittest
from pathlib import Path

import numpy as np

from sam3_modelscope import find_checkpoint
from text_segment import rank_candidates, select_mask


def candidate(mask, confidence):
    return {"mask": mask, "confidence": confidence, "prompt": "bracelet", "box": [0, 0, 20, 20]}


class TextMaskTests(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((20, 20), bool)
        self.a[3:10, 3:10] = True
        self.a[5:8, 5:8] = False
        self.b = np.zeros_like(self.a)
        self.b[11:17, 11:17] = True

    def test_rank_and_hole(self):
        ranked = rank_candidates([candidate(self.a, 0.9), candidate(self.b, 0.8)])
        np.testing.assert_array_equal(select_mask(ranked), self.a)
        self.assertFalse(select_mask(ranked)[6, 6])

    def test_union_and_index(self):
        ranked = rank_candidates([candidate(self.a, 0.9), candidate(self.b, 0.8)])
        np.testing.assert_array_equal(select_mask(ranked, "union"), self.a | self.b)
        np.testing.assert_array_equal(select_mask(ranked, index=1), self.b)

    def test_empty_and_full_masks_are_filtered(self):
        ranked = rank_candidates([
            candidate(np.ones_like(self.a), 0.99),
            candidate(np.zeros_like(self.a), 0.99),
        ])
        self.assertIsNone(select_mask(ranked))

    def test_depth_reranking(self):
        edges = self.b.astype(float)
        ranked = rank_candidates(
            [candidate(self.a, 0.9), candidate(self.b, 0.8)],
            edges,
            depth_weight=0.5,
        )
        np.testing.assert_array_equal(select_mask(ranked), self.b)

    def test_depth_shape_mismatch(self):
        with self.assertRaises(ValueError):
            rank_candidates([candidate(self.a, 0.9)], np.zeros((2, 2)))

    def test_find_checkpoint_recursively(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "nested" / "sam3.pt"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"test")
            self.assertEqual(find_checkpoint(tmp), checkpoint.resolve())

    def test_find_checkpoint_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                find_checkpoint(tmp)


if __name__ == "__main__":
    unittest.main()
