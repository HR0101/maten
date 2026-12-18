from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from maten import edit, music, video
from maten.config import Config


class TestVideoEdit(unittest.TestCase):
  def _make_dummy_video(self, path: str, frames: int = 20, w: int = 64, h: int = 48, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for i in range(frames):
      img = np.full((h, w, 3), min(255, i * 10), dtype=np.uint8)
      writer.write(img)
    writer.release()

  def test_seek_output_no_double_clip_start(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      vpath = str(Path(tmp) / "test.mp4")
      self._make_dummy_video(vpath, frames=30)
      info = video.probeVideo(vpath)
      clip = video.ClipRange(start=10, end=25)
      cfg = Config(fitMode="loop")
      with video.VideoSource(info, clip, (64, 48), 10.0, 15, cfg) as src:
        pos = src._sourcePosition(0)
        self.assertEqual(pos, 10.0)
        src.seekOutput(0)
        self.assertEqual(src._cursor, 10)
        frame, _ = src.read()
        self.assertIsNotNone(frame)

  def test_strobe_rejection_and_dissolve(self) -> None:
    rng = np.random.default_rng(42)
    sceneA = rng.integers(0, 120, (36, 64, 3), dtype=np.uint8)
    flash = np.full((36, 64, 3), 255, dtype=np.uint8)
    sceneB = rng.integers(130, 255, (36, 64, 3), dtype=np.uint8)

    thumbs = [
      (0, video._thumbnail(sceneA)),
      (1, video._thumbnail(flash)),
      (2, video._thumbnail(sceneA)),
    ]
    cuts = video._cutsBetween(thumbs, cutThreshold=0.03)
    self.assertEqual(cuts, [])

    dissolveThumbs = [(i, video._thumbnail(sceneA)) for i in range(10)]
    dissolveThumbs.append((10, video._thumbnail(sceneB)))
    cutsDissolve = video._cutsBetween(dissolveThumbs, cutThreshold=0.03)
    self.assertIn(10, cutsDissolve)

  def test_edit_plan_short_shots_and_empty_bars(self) -> None:
    stEmpty = music.Structure(
      beats=np.empty((0,), dtype=np.float64),
      bars=np.empty((0,), dtype=np.float64),
      barIntensity=np.empty((0,), dtype=np.float32),
      drops=np.empty((0,), dtype=np.float64),
    )
    plan = edit.buildEditPlan(stEmpty, [(0, 1), (2, 5), (6, 10)], fps=30.0, frameCount=30)
    self.assertGreaterEqual(len(plan), 1)
    for seg in plan:
      self.assertGreater(seg.sourceEnd, seg.sourceStart)


if __name__ == "__main__":
  unittest.main()
