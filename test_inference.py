"""Regression checks for temporal leakage, accidental label use and tracker-ID leakage."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from features import geometry
from motion import motion_descriptor
from predict import CollisionDetector,read_boxes
from prepare_dad import ROOT


class CausalityTests(unittest.TestCase):
    def test_label_column_not_an_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            rows=["000001 99 car 10 15 60 70","000002 99 car 12 14 70 75"]
            for name,flag in (("first",1),("second",0)):
                (path/(name+".txt")).write_text("\n".join(f"{r} {flag}" for r in rows))
            np.testing.assert_array_equal(read_boxes(path/"first.txt"),read_boxes(path/"second.txt"))

    def test_future_and_track_numbers(self):
        rng=np.random.default_rng(107)
        box=rng.uniform(5,150,(43,6,6)).astype('float32')
        box[...,2:4]+=box[...,:2]
        box[...,4]=4
        changed=box.copy()
        changed[...,5]=rng.integers(0,5000,box.shape[:2])
        changed[17:]=0
        for encode in (lambda x:geometry(x)[0],lambda x:geometry(x)[1],motion_descriptor):
            expected=encode(box)[:17]
            np.testing.assert_array_equal(expected,encode(changed)[:17])
            np.testing.assert_array_equal(expected,encode(box[:17]))

    def test_empty_online_input(self):
        model=ROOT/"results"/"collision_model.joblib"
        if not model.exists():
            self.skipTest("Run training first")
        detector=CollisionDetector.load(model)
        empty=np.zeros((3,19,6),dtype='float32')
        batch=detector.clip(empty)
        stream=detector.stream()
        for t in range(3):
            step=stream.step([])
            self.assertTrue(step["unknown"])
            self.assertGreaterEqual(step["uncertainty"],.95)
            self.assertAlmostEqual(step["probability"],batch["probability"][t],places=5)


if __name__=="__main__":
    unittest.main()
