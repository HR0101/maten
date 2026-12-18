from __future__ import annotations

import unittest

import numpy as np

from maten import render
from maten.config import Config
from maten.errors import RenderError


class TestRender(unittest.TestCase):
  def test_shader_files_load(self) -> None:
    for name in (
      "line.vert", "line.frag",
      "face.vert", "face.frag",
      "fullscreen.vert", "blur.frag", "composite.frag",
    ):
      src = render._load_shader(name)
      self.assertIn("#version 330", src)

  def test_null_renderer_lifecycle(self) -> None:
    cfg = Config()
    with render.NullRenderer(64, 48, cfg) as r:
      frame = np.full((48, 64, 3), 42, dtype=np.uint8)
      out = r.draw(frame, None, None)
      self.assertEqual(out.shape, (48, 64, 3))
      self.assertEqual(int(out[0, 0, 0]), 42)
    r.release()

  def test_moderngl_renderer_draw_and_release(self) -> None:
    cfg = Config()
    try:
      r = render.ModernGLRenderer(64, 48, cfg)
    except RenderError:
      self.skipTest("OpenGL context not available in this environment")
      return
    try:
      frame = np.full((48, 64, 3), 80, dtype=np.uint8)
      faces = np.array([[10.0, 10.0, 30.0, 10.0, 0.0, 10.0, 4.0, 0.8, 0.2, 0.6, 1.0]], dtype=np.float32)
      lines = np.array([[10.0, 10.0, 30.0, 10.0, 2.0, 0.2, 0.6, 1.0, 0.9, 0.5]], dtype=np.float32)
      out = r.draw(frame, faces, lines, zoom=0.01, beat=0.5, intensity=0.8, time=0.2, flash=0.1, fade=1.0)
      self.assertEqual(out.shape, (48, 64, 3))
      self.assertEqual(out.dtype, np.uint8)
    finally:
      r.release()
      r.release()


if __name__ == "__main__":
  unittest.main()
