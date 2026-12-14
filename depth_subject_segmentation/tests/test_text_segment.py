import unittest
import numpy as np
from text_segment import rank_candidates, select_mask

def candidate(mask, confidence):
    return {"mask": mask, "confidence": confidence, "prompt": "bracelet", "box": [0,0,20,20]}

class TextMaskTests(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((20,20), bool)
        self.a[3:10,3:10] = True
        self.a[5:8,5:8] = False
        self.b = np.zeros_like(self.a)
        self.b[11:17,11:17] = True

    def test_rank_and_hole(self):
        r = rank_candidates([candidate(self.a,.9),candidate(self.b,.8)])
        np.testing.assert_array_equal(select_mask(r),self.a)
        self.assertFalse(select_mask(r)[6,6])

    def test_union(self):
        r = rank_candidates([candidate(self.a,.9),candidate(self.b,.8)])
        np.testing.assert_array_equal(select_mask(r,"union"), self.a|self.b)
        np.testing.assert_array_equal(select_mask(r,index=1), self.b)

    def test_empty_and_full(self):
        r = rank_candidates([candidate(np.ones_like(self.a),.99),candidate(np.zeros_like(self.a),.99)])
        self.assertIsNone(select_mask(r))

    def test_depth_rerank(self):
        edges = self.b.astype(float)
        r = rank_candidates([candidate(self.a,.9),candidate(self.b,.8)],edges,depth_weight=.5)
        np.testing.assert_array_equal(select_mask(r), self.b)

    def test_depth_mismatch(self):
        with self.assertRaises(ValueError):
            rank_candidates([candidate(self.a,.9)], np.zeros((2,2)))

if __name__ == "__main__":
    unittest.main()
