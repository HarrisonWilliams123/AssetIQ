"""Synthetic API and state-machine tests; no weights, CUDA or test data needed."""
from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest
import numpy as np
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assetiq.streaming import FEATURES, StreamEngine
from assetiq.api import create_app

TH = 12.029289245605469
BASE = datetime(2020, 2, 1)

def reading(i, value=20.0, segment="s1", seconds=None):
    stamp = BASE + timedelta(seconds=i*10 if seconds is None else seconds)
    sensors = {f:0.0 for f in FEATURES}
    sensors["tp2"] = value
    return {"timestamp":stamp.isoformat(), "segment_id":segment, "sensors":sensors}

def payload(rows, asset="asset1", partition="demo"):
    return {"asset_id":asset,"partition":partition,"readings":rows}

def mock_score(x):
    return x[:, -1, 0].astype(np.float32)

class APITests(unittest.TestCase):
    def setUp(self):
        self.engine=StreamEngine(mock_score, TH, {"candidate":"C01","production_approved":False}, max_streams=2)
        self.ctx=TestClient(create_app(lambda:self.engine))
        self.client=self.ctx.__enter__()

    def tearDown(self):
        self.ctx.__exit__(None,None,None)

    def post(self, rows, stream="demo", **kwargs):
        return self.client.post(f"/v1/streams/{stream}/readings",json=payload(rows,**kwargs))

    def test_health_and_model(self):
        self.assertEqual(self.client.get("/health").json()["status"],"ready")
        self.assertFalse(self.client.get("/v1/model").json()["production_approved"])

    def test_warmup_confirmation_recovery_and_cross_request(self):
        data=self.post([reading(i) for i in range(59)]).json()["results"]
        self.assertTrue(all(not r["ready"] and r["anomaly_score"] is None for r in data))
        rows=self.post([reading(59),reading(60),reading(61),reading(62,TH)]).json()["results"]
        self.assertEqual([r["alert_active"] for r in rows],[False,False,True,False])
        self.assertEqual([r["simulated_notification"] for r in rows],[False,False,True,False])
        self.assertTrue(all(not r["real_notification_sent"] for r in rows))

    def test_gap_and_segment_reset(self):
        self.post([reading(i) for i in range(62)])
        rows=self.post([reading(66),reading(67,segment="s2")]).json()["results"]
        self.assertEqual([r["reset_reason"] for r in rows],["interval_outside_8_to_15_seconds","segment_change"])
        self.assertTrue(all(r["buffered_readings"]==1 and not r["ready"] and not r["alert_active"] for r in rows))

    def test_duplicate_order_and_atomicity(self):
        self.post([reading(0),reading(1)])
        before=self.client.get("/v1/streams/demo").json()
        self.assertEqual(self.post([reading(2),reading(1)]).status_code,409)
        self.assertEqual(self.client.get("/v1/streams/demo").json(),before)
        self.assertEqual(self.post([reading(1)]).status_code,409)
        self.assertEqual(self.post([reading(2)]).status_code,200)

    def test_asset_partition_isolation(self):
        self.post([reading(0)])
        self.assertEqual(self.post([reading(1)],asset="asset2").status_code,409)
        self.assertEqual(self.post([reading(1)],partition="validation").status_code,409)
        self.assertEqual(self.post([reading(0)],stream="other",asset="asset2").status_code,200)
        self.assertEqual(self.client.get("/v1/streams/other").json()["buffered_readings"],1)

    def test_validation_errors(self):
        for field,value in [("comp",0.5),("tp2","1.0"),("tp2",True),("oil_temperature",1e100)]:
            row=reading(0);row["sensors"][field]=value
            self.assertEqual(self.post([row]).status_code,422)
        row=reading(0);del row["sensors"]["h1"]
        self.assertEqual(self.post([row]).status_code,422)
        row=reading(0);row["sensors"]["unknown"]=1
        self.assertEqual(self.post([row]).status_code,422)
        row=reading(0);row["timestamp"]+="Z"
        self.assertEqual(self.post([row]).status_code,422)
        self.assertEqual(self.post([]).status_code,422)
        self.assertEqual(self.post([reading(i) for i in range(513)]).status_code,422)
        self.assertEqual(self.post([reading(0)],partition="test").status_code,422)
        self.assertEqual(self.client.get("/v1/streams/demo").status_code,404)

    def test_capacity_and_delete(self):
        self.post([reading(0)],stream="a");self.post([reading(0)],stream="b")
        self.assertEqual(self.post([reading(0)],stream="c").status_code,429)
        self.assertTrue(self.client.delete("/v1/streams/a").json()["deleted"])
        self.assertEqual(self.client.get("/v1/streams/a").status_code,404)
        self.assertEqual(self.post([reading(0)],stream="c").status_code,200)

    def test_backend_failure_atomicity(self):
        self.post([reading(i) for i in range(59)])
        before=self.client.get("/v1/streams/demo").json()
        def fail(x):
            raise RuntimeError("synthetic backend failure")
        self.engine.score_fn=fail
        self.assertEqual(self.post([reading(59)]).status_code,503)
        self.assertEqual(self.client.get("/v1/streams/demo").json(),before)
        self.engine.score_fn=mock_score
        self.assertTrue(self.post([reading(59)]).json()["results"][0]["ready"])

    def test_batch_partition_equivalence(self):
        rows=[reading(i,value=0.0 if i%13==0 else 20.0) for i in range(125)]
        whole=self.post(rows,stream="whole").json()["results"]
        split=[]
        for i in range(0,len(rows),9):
            split.extend(self.post(rows[i:i+9],stream="split").json()["results"])
        self.assertEqual(whole,split)

if __name__=="__main__":
    unittest.main()
