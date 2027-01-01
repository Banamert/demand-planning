import csv
from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
from forecast import (DAYS,HORIZON,SKUS,build,evaluate,features,generate,predict,replenishment,score,write)

class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=generate()
        cls.report=build()
    def test_synthetic_shape(self):
        self.assertEqual(self.data.shape,(12,730))
        self.assertTrue((self.data>=0).all())
        np.testing.assert_array_equal(self.data,generate())
    def test_forecast_does_not_read_future_observations(self):
        original=self.data[0].copy()
        changed=original.copy()
        changed[600:]=999999
        a=predict(original,0,600)
        b=predict(changed,0,600)
        for k in a:
            np.testing.assert_allclose(a[k],b[k])
    def test_seasonal_naive_repeats_only_last_week(self):
        y=np.arange(100)
        preds=predict(y,0,70)['seasonal_naive']
        np.testing.assert_equal(preds,np.tile(y[63:70],4))
    def test_calendar_features_known_in_advance(self):
        f=features(range(DAYS,DAYS+HORIZON),0)
        self.assertEqual(f.shape,(HORIZON,10))
        self.assertTrue(np.isfinite(f).all())
    def test_score_definition_and_zero(self):
        s=score([100,50],[80,60])
        self.assertAlmostEqual(s["wape"],20)
        self.assertAlmostEqual(s["mae"],15)
        self.assertAlmostEqual(s["bias"],-100*10/150)
        self.assertIsNone(score([0],[1])["wape"])
    def test_holdout_bounded(self):
        with self.assertRaises(ValueError):
            evaluate(self.data,[DAYS-1])
    def test_selection_not_based_on_holdout(self):
        r=self.report
        self.assertEqual(r["champion"],min(r["validation"],key=lambda k:r["validation"][k]["wape"]))
        self.assertEqual(r["holdout_start"],"2026-12-04")
        self.assertEqual(r["forecast_start"],"2027-01-01")
        self.assertLess(r["holdout"]["ridge"]["wape"],r["holdout"]["seasonal_naive"]["wape"])
    def test_forecasts_nonnegative(self):
        for p in self.report["products"]:
            self.assertEqual(len(p["future"]),HORIZON)
            self.assertTrue(all(v>=0 for v in p["future"]))
    def test_pack_rounding_and_no_reorder(self):
        f=[10]*28
        a=replenishment(f,0,3,7,.95,23,0,0,12)
        self.assertEqual(a["target"],100)
        self.assertEqual(a["reorder_point"],30)
        self.assertEqual(a["order_qty"],84)
        b=replenishment(f,0,3,7,.95,100,10,0,12)
        self.assertEqual(b["order_qty"],0)
    def test_backorders_and_on_order(self):
        f=[10]*28
        a=replenishment(f,0,3,7,.95,40,30,10,10)
        self.assertEqual(a["position"],60)
        self.assertEqual(a["order_qty"],40)
    def test_higher_service_and_lead_do_not_lower_target(self):
        f=[10]*28
        a=replenishment(f,8,2,7,.90,30,0,0,1)
        b=replenishment(f,8,5,7,.99,30,0,0,1)
        self.assertGreater(b["safety_stock"],a["safety_stock"])
        self.assertGreater(b["target"],a["target"])
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            replenishment([10]*28,5,0,7,.95,50,0,0,1)
        with self.assertRaises(ValueError):
            replenishment([10]*28,5,4,7,.95,-50,0,0,1)
    def test_policy_reconciles(self):
        orders=[]
        for p in self.report["products"]:
            policy=replenishment(p["future"],p["sigma"],p["lead"],7,.95,p["on_hand"],p["on_order"],p["backorders"],p["pack"])
            self.assertEqual(policy,p["policy"])
            self.assertEqual(policy["order_qty"]%p["pack"],0)
            orders.append(policy["order_qty"])
        self.assertIn(0,orders)
        self.assertGreater(max(orders),0)
    def test_exports_match(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            r=write(root)
            self.assertEqual(json.loads((root/"report.json").read_text()),r)
            with (root/"replenishment.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),12)
            self.assertEqual(sum(int(x["order_qty"]) for x in rows),sum(p["policy"]["order_qty"] for p in r["products"]))
            html=(root/"index.html").read_text()
            payload=html.split('<script type="application/json" id="data">')[1].split('</script>')[0]
            self.assertEqual(json.loads(payload),r)

if __name__=="__main__":
    unittest.main()
