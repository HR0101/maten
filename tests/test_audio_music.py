from __future__ import annotations

import unittest
import numpy as np

from maten import audio, music


class TestAudioMusic(unittest.TestCase):
  def test_analysis_sample_empty_and_single(self) -> None:
    anaEmpty = audio.Analysis(
      sampleRate=22050,
      duration=1.0,
      tempo=120.0,
      times=np.empty((0,), dtype=np.float32),
      beats=np.empty((0,), dtype=np.float64),
      onset=np.empty((0,), dtype=np.float32),
      bands={"low": np.empty((0,), dtype=np.float32)},
    )
    out = anaEmpty.sample("low", np.array([0.0, 0.5]))
    self.assertTrue(np.allclose(out, 0.0))

    anaSingle = audio.Analysis(
      sampleRate=22050,
      duration=1.0,
      tempo=120.0,
      times=np.array([0.5], dtype=np.float32),
      beats=np.array([0.5], dtype=np.float64),
      onset=np.array([0.8], dtype=np.float32),
      bands={"low": np.array([0.4], dtype=np.float32)},
    )
    outSingle = anaSingle.sample("low", np.array([0.0, 1.0]))
    self.assertTrue(np.allclose(outSingle, 0.4))

  def test_normalize_nan_and_zero(self) -> None:
    arr = np.array([np.nan, 0.0, np.inf, 0.0], dtype=np.float32)
    normed = audio._normalize(arr)
    self.assertTrue(np.all(np.isfinite(normed)))
    self.assertTrue(np.allclose(normed, 0.0))

  def test_structure_empty_and_single_bar(self) -> None:
    stEmpty = music.Structure(
      beats=np.empty((0,), dtype=np.float64),
      bars=np.empty((0,), dtype=np.float64),
      barIntensity=np.empty((0,), dtype=np.float32),
      drops=np.empty((0,), dtype=np.float64),
    )
    self.assertEqual(stEmpty.intensityAt(1.0), 1.0)
    self.assertEqual(stEmpty.barIndexAt(1.0), 0)

    stSingle = music.Structure(
      beats=np.array([0.0], dtype=np.float64),
      bars=np.array([0.0], dtype=np.float64),
      barIntensity=np.array([0.7], dtype=np.float32),
      drops=np.empty((0,), dtype=np.float64),
    )
    self.assertAlmostEqual(stSingle.intensityAt(5.0), 0.7, places=5)


if __name__ == "__main__":
  unittest.main()
