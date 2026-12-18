from __future__ import annotations

import math
import unittest

import numpy as np

from maten import anim, lines
from maten.config import Config


class TestLinesAnim(unittest.TestCase):
  def test_double_angle_merge_across_zero_pi_boundary(self) -> None:
    s1 = [10.0, 50.0, 60.0, 50.0 + 50.0 * math.tan(math.radians(1.0))]
    s2 = [65.0, 50.0, 115.0, 50.0 - 50.0 * math.tan(math.radians(1.0))]
    merged = lines._mergeSegments(np.array([s1, s2], dtype=np.float32))
    self.assertEqual(merged.shape[0], 1)
    d = merged[0, 2:4] - merged[0, 0:2]
    ang = math.degrees(math.atan2(abs(d[1]), abs(d[0])))
    self.assertLess(ang, 5.0)

  def test_safe_ema_nan_recovery(self) -> None:
    val = lines._safeEma(math.nan, 0.5, 0.5, default=0.0)
    self.assertAlmostEqual(val, 0.5)
    val2 = lines._safeEma(0.5, math.nan, 0.5, default=0.0)
    self.assertAlmostEqual(val2, 0.5)
    val3 = lines._safeEma(math.nan, math.inf, 0.5, default=0.25)
    self.assertAlmostEqual(val3, 0.25)

  def test_tracker_zero_lines_frame_and_building_edge(self) -> None:
    cfg = Config(procScale=1.0, detectEvery=1)
    tracker = lines.LineTracker(cfg, (128, 96))
    black = np.zeros((96, 128), dtype=np.uint8)
    tracks = tracker.update(black)
    self.assertEqual(tracks, [])

  def test_beat_envelope_and_build_instances_empty(self) -> None:
    cfg = Config()
    env = anim.beatEnvelope(np.array([0.0, 0.5, math.nan]), np.array([math.nan, 0.2, 0.2]), cfg)
    self.assertTrue(np.all(np.isfinite(env)))
    faces, lineInsts = anim.buildInstances([], 0.5, None, cfg, (128, 96))
    self.assertEqual(faces.shape, (0, anim.FACE_STRIDE))
    self.assertEqual(lineInsts.shape, (0, anim.STRIDE))

  def test_try_place_rejects_nan(self) -> None:
    occ = np.zeros((16, 16), dtype=np.uint8)
    badPoly = np.array([[0.0, 0.0], [math.nan, 1.0], [2.0, 2.0], [0.0, 2.0]], dtype=np.float32)
    self.assertFalse(anim._tryPlace(occ, badPoly, 0.1))


if __name__ == "__main__":
  unittest.main()
