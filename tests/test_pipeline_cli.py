from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maten import pipeline
from maten.__main__ import _buildConfig, buildParser
from maten.config import Config
from maten.errors import ConfigError, EncodeError
from maten.preview import AudioPreviewPlayer


class TestPreviewPlayer(unittest.TestCase):
  def test_preview_player_stop_idempotent(self) -> None:
    player = AudioPreviewPlayer("nonexistent.wav", startSec=0.0, durationSec=1.0)
    self.assertFalse(player.start())
    player.stop()
    player.stop()


class TestPipelineCli(unittest.TestCase):
  def test_cli_precedence_style_careful_preset_flag(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      presetPath = Path(tmp) / "p.json"
      presetPath.write_text('{"hue": 0.11, "lineWidth": 5.0}', encoding="utf-8")
      parser = buildParser(showAll=False)
      args = parser.parse_args([
        "--style", "neon",
        "--careful",
        "--preset", str(presetPath),
        "--hue", "0.77",
      ])
      cfg = _buildConfig(args)
      self.assertAlmostEqual(cfg.hue, 0.77)
      self.assertAlmostEqual(cfg.lineWidth, 5.0)
      self.assertAlmostEqual(cfg.procScale, 1.0)
      self.assertAlmostEqual(cfg.saturation, 0.95)

  def test_ffmpeg_command_protocol_whitelist(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      audioPath = Path(tmp) / "a.wav"
      audioPath.write_bytes(b"RIFF")
      outPath = Path(tmp) / "out.mp4"
      cfg = Config(audio=str(audioPath), out=str(outPath))
      cmd = pipeline._ffmpegCommand("/usr/bin/ffmpeg", cfg, 1280, 720, 30.0)
      wlIndices = [i for i, tok in enumerate(cmd) if tok == "-protocol_whitelist"]
      self.assertEqual(len(wlIndices), 2)
      self.assertEqual(cmd[wlIndices[0] + 1], "pipe")
      self.assertEqual(cmd[wlIndices[1] + 1], "file")

  def test_output_path_rejects_bad_ext_and_symlink(self) -> None:
    with self.assertRaises(ConfigError):
      pipeline._validateOutputPath("bad.avi")
    with tempfile.TemporaryDirectory() as tmp:
      target = Path(tmp) / "real.mp4"
      target.write_bytes(b"")
      link = Path(tmp) / "link.mp4"
      link.symlink_to(target)
      with self.assertRaises(ConfigError):
        pipeline._validateOutputPath(str(link))

  def test_output_range_and_describe_fit(self) -> None:
    cfg = Config(start=1.0, duration=2.0)
    s, e, count = pipeline._outputRange(cfg, 10.0, 30.0)
    self.assertEqual((s, e, count), (30, 90, 60))
    self.assertIn("invalid", pipeline._describeFit(0.0, 5.0))

  def test_encoder_close_timeout_kills_process(self) -> None:
    with mock.patch("maten.pipeline.subprocess.Popen") as popenMock:
      proc = mock.MagicMock()
      proc.stdin = mock.MagicMock()
      proc.stdin.closed = False
      proc.wait.side_effect = [
        subprocess.TimeoutExpired("ffmpeg", 60),
        subprocess.TimeoutExpired("ffmpeg", 5),
        0,
      ]
      popenMock.return_value = proc
      enc = pipeline.Encoder(["ffmpeg"])
      with self.assertRaises(EncodeError):
        enc.close(check=True)
      proc.terminate.assert_called_once()
      proc.kill.assert_called_once()


if __name__ == "__main__":
  unittest.main()
