import unittest
import numpy as np
from portfolio import weighted_average, contained_value, simulate, fit_and_evaluate

class TestPortfolio(unittest.TestCase):
    def test_mass_weighted_ppm(self):
        self.assertAlmostEqual(weighted_average([180,220],[350,420]),201.8181818181818)
        self.assertAlmostEqual(contained_value(770,201.8181818181818,10000),1554000)
    def test_bad_inputs(self):
        for masses in ([0,1],[-1,10],[1], [float('nan'),2]):
            with self.assertRaises(ValueError): weighted_average([180,220],masses)
        with self.assertRaises(ValueError): contained_value(50,100,-1)
    def test_group_label(self):
        lots,bags,photos=simulate(n_lots=3,bags_per_lot=2,photos_per_bag=2)
        self.assertEqual(len(lots),3);self.assertEqual(len(bags),6);self.assertEqual(len(photos),12)
        self.assertTrue(all("assay_ppm" not in b for b in bags))
        self.assertEqual(len({x["lot_id"] for x in lots}),3)
        self.assertTrue(all(np.all(np.isfinite(x["features"])) for x in photos))
    def test_end_to_end(self):
        m,results,demo=fit_and_evaluate()
        self.assertEqual(m["train_lots"]+m["calibration_lots"]+m["test_lots"],90)
        self.assertEqual(len(results),18); self.assertEqual(len(demo),5)
        self.assertTrue(0<=m["photo_accuracy"]<=1)
        self.assertTrue(all(r["lower_ppm"]<=r["estimate_ppm"]<=r["upper_ppm"] for r in results))

if __name__=="__main__": unittest.main()
