from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from maten.config import (
  BUILTIN_STYLES,
  MAX_PRESET_BYTES,
  Config,
  validateBuiltinStyles,
)
from maten.errors import ConfigError


class TestConfig(unittest.TestCase):
  def test_builtin_styles_valid(self) -> None:
    validateBuiltinStyles()
    for name in ("default", "careful", "neon", "minimal", "kinetic", "monochrome"):
      self.assertIn(name, BUILTIN_STYLES)

  def test_apply_unknown_style_raises(self) -> None:
    cfg = Config()
    with self.assertRaises(ConfigError):
      cfg.applyStyle("nonexistent_style")

  def test_reject_nan_in_json(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      p = Path(tmp) / "nan.json"
      p.write_text('{"hue": NaN}', encoding="utf-8")
      with self.assertRaises(ConfigError):
        Config.load(str(p))

  def test_reject_oversized_preset(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      p = Path(tmp) / "huge.json"
      p.write_bytes(b" " * (MAX_PRESET_BYTES + 1))
      with self.assertRaises(ConfigError):
        Config.load(str(p))

  def test_validate_finite_and_order(self) -> None:
    cfg = Config(cannyLow=250.0, cannyHigh=100.0)
    with self.assertRaises(ConfigError):
      cfg.validate()

    cfg2 = Config(hue=math.nan)
    with self.assertRaises(ConfigError):
      cfg2.validate()

  def test_save_and_load_roundtrip(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      p = Path(tmp) / "preset.json"
      cfg = Config()
      cfg.applyStyle("careful")
      cfg.save(str(p))
      loaded = Config.load(str(p))
      self.assertAlmostEqual(loaded.procScale, 1.0)
      self.assertEqual(loaded.maxTracks, 1200)
      self.assertEqual(loaded.detectEvery, 1)


if __name__ == "__main__":
  unittest.main()
