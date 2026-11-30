"""Regression checks for temporal leakage, accidental label use and tracker-ID leakage."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from anticipation import AnticipationDetector
from gpu_models import teacher_geometry
from features import geometry
from motion import motion_descriptor
from predict import CollisionDetector,read_boxes
from prepare_dad import ROOT


class CausalityTests(unittest.TestCase):
    def test_visual_geometry_matches_training_encoder(self):
        boxes = read_boxes(ROOT/"data/batches/testing/batch_001.npz")[:24]
        nodes, scene = geometry(boxes)
        n, s = teacher_geometry(torch.tensor(boxes[None]).float())
        np.testing.assert_allclose(n[0], nodes, atol=2e-6)
        np.testing.assert_allclose(s[0], scene[:, :s.shape[-1]], atol=2e-6)

    def test_numeric_checkpoint_stream_and_gpu(self):
        boxes = read_boxes(ROOT/"data/batches/testing/batch_001.npz")
        boxes = np.tile(boxes, (2, 1, 1))
        boxes[30] = 0
        cpu = AnticipationDetector.load(device="cpu").clip(boxes)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        detector = AnticipationDetector.load(device=device)
        batch = detector.clip(boxes)
        np.testing.assert_allclose(cpu["probability"], batch["probability"], atol=3e-5)
        self.assertTrue(batch["unknown"][30])
        self.assertGreaterEqual(float(batch["uncertainty"][30]), .94999)
        stream = detector.stream()
        for t, frame in enumerate(boxes):
            out = stream.step(frame)
            self.assertAlmostEqual(out["probability"], batch["probability"][t], delta=3e-5)
            self.assertEqual(out["warning"], batch["warning"][t])

    def test_visual_checkpoint_future_and_alignment(self):
        path = ROOT/"results/anticipation_visual.pt"
        if not path.exists():
            self.skipTest("Train the optional visual checkpoint first")
        detector = AnticipationDetector.load(path)
        boxes = read_boxes(ROOT/"data/batches/testing/batch_001.npz")[:12]
        rng = np.random.default_rng(55)
        visual = rng.random((12, 20, 4096), dtype=np.float32)
        batch = detector.clip(boxes, visual)
        prefix = detector.clip(boxes[:6], visual[:6])
        np.testing.assert_allclose(batch["probability"][:6], prefix["probability"], atol=3e-5)
        with self.assertRaises(ValueError):
            detector.clip(boxes, visual[:6])
        visual[:1] = np.nan
        blackout = detector.clip(boxes[:1], visual[:1])
        self.assertTrue(blackout["unknown"][0])
        self.assertTrue(np.isfinite(blackout["probability"][0]))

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
