import unittest
import numpy as np
from segment import segment

class Smoke(unittest.TestCase):
    def test_methods(self):
        y,x=np.mgrid[:96,:96]; obj=(x-48)**2+(y-48)**2<30**2
        d=np.where(obj,.7+.15*x/96,.1+.05*y/96).astype(np.float32)
        fg=((x-48)**2+(y-48)**2<8**2); bg=(x<5)
        for method in ('otsu','gmm','watershed','geodesic','minimax','rag'):
            with self.subTest(method=method):
                m,_=segment(d,method,fg=fg,bg=bg,n_segments=150)
                self.assertEqual(m.shape,d.shape); self.assertEqual(m.dtype,bool)
                self.assertTrue(m.any()); self.assertFalse(m.all())
    def test_constant(self):
        with self.assertRaises(ValueError): segment(np.ones((32,32)))
