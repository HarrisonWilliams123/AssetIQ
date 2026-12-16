"""Synthetic tests for the fixed execution shape, independent of CUDA/MLflow."""
from pathlib import Path
import sys
import unittest
import numpy as np
from fastapi.testclient import TestClient
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assetiq.fixed_batch import FixedBatchScorer, EXECUTION_BATCH
from assetiq.streaming import FEATURES, StreamEngine
from assetiq.api import create_app


class FixedBatchTests(unittest.TestCase):
    def test_fixed_shape_padding_and_order(self):
        for n in (1, 64, 127, 512):
            with self.subTest(n=n):
                x=np.zeros((n,60,15),dtype=np.float32)
                x[:, -1, 0]=np.arange(1,n+1,dtype=np.float32)
                original=x.copy()
                def predict(full):
                    self.assertEqual(full.shape,(512,60,15))
                    self.assertEqual(full.dtype,np.float32)
                    np.testing.assert_array_equal(full[:n],x)
                    if n<512:
                        np.testing.assert_array_equal(full[n:],np.repeat(x[-1:],512-n,axis=0))
                    return full[:,-1,0].copy()
                result=FixedBatchScorer(predict)(x)
                self.assertEqual(result.shape,(n,))
                np.testing.assert_array_equal(result,x[:,-1,0])
                np.testing.assert_array_equal(original,x)

    def test_invalid_requests_do_not_call_backend(self):
        def forbidden(_): self.fail("Backend called for invalid input")
        f=FixedBatchScorer(forbidden)
        bad=np.zeros((1,60,15),dtype=np.float32)
        bad[0,0,0]=np.nan
        for x in (np.zeros((0,60,15),np.float32),np.zeros((513,60,15),np.float32),
                  np.zeros((1,59,15),np.float32),np.zeros((1,60,15),np.float64),bad):
            with self.assertRaises(ValueError): f(x)

    def test_invalid_model_outputs_rejected(self):
        x=np.zeros((1,60,15),dtype=np.float32)
        for output in (np.zeros(511),np.full(512,np.nan),np.full(512,-1.0),np.zeros((512,1))):
            with self.assertRaises(RuntimeError):
                FixedBatchScorer(lambda _:output)(x)

    def test_duplicate_padding_cannot_make_alerts_or_change_stream_state(self):
        calls=[]
        def predict(full):
            calls.append(full.shape[0])
            # Padding receives the same high score as the actual window:
            # only actual returned scores may advance the confirmation count.
            return np.full(512,20,dtype=np.float32)
        engine=StreamEngine(FixedBatchScorer(predict),12.029289245605469,
                            {"candidate":"C01","production_approved":False})
        start=datetime(2020,2,1)
        def reading(i):
            return {"timestamp":(start+timedelta(seconds=10*i)).isoformat(),
                    "segment_id":"s1","sensors":{f:0.0 for f in FEATURES}}
        def payload(indices):
            return {"asset_id":"demo","partition":"demo","readings":[reading(i) for i in indices]}
        with TestClient(create_app(lambda:engine)) as client:
            endpoint="/v1/streams/s1/readings"
            warm=client.post(endpoint,json=payload(range(59))).json()["results"]
            self.assertTrue(all(not r["ready"] for r in warm))
            self.assertEqual(calls,[])
            first=client.post(endpoint,json=payload([59])).json()["results"]
            self.assertEqual(len(first),1)
            self.assertTrue(first[0]["ready"])
            self.assertFalse(first[0]["alert_active"])
            final=client.post(endpoint,json=payload([60,61])).json()["results"]
            self.assertEqual([r["alert_active"] for r in final],[False,True])
            self.assertEqual([r["simulated_notification"] for r in final],[False,True])
            self.assertTrue(all(not r["real_notification_sent"] for r in final))
            self.assertEqual(calls,[512,512])

    def test_backend_failure_propagates(self):
        def fail(_): raise RuntimeError("synthetic failure")
        with self.assertRaises(RuntimeError): 
            FixedBatchScorer(fail)(np.zeros((1,60,15),np.float32))


if __name__=="__main__":
    unittest.main()
