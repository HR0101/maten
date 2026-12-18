"""maten.preview — --preview 時のバックグラウンド音声同期再生と安全なプロセス回収を行うモジュール。"""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import TracebackType


class AudioPreviewPlayer:
  """ffmpeg で切り出した一時 WAV を OS 既定の軽量プレイヤーで非同期再生するクラス。"""

  _AFPLAY_PATH = "/usr/bin/afplay"
  _MACOS_LATENCY_SEC = 0.10
  _FFPLAY_LATENCY_SEC = 0.25

  def __init__(
    self,
    audioPath: str,
    startSec: float = 0.0,
    durationSec: float = 0.0,
  ) -> None:
    self._audioPath = audioPath
    self._startSec = max(0.0, float(startSec))
    self._durationSec = max(0.0, float(durationSec))

    self._ffmpegCmd = shutil.which("ffmpeg")
    self._playerCmd, self._latencyOffsetSec = self._resolvePlayer()

    self._lock = threading.Lock()
    self._tempDir: tempfile.TemporaryDirectory[str] | None = None
    self._proc: subprocess.Popen[bytes] | None = None
    self._startTime: float | None = None
    self._atexitRegistered = False

  @classmethod
  def _resolvePlayer(cls) -> tuple[list[str] | None, float]:
    if sys.platform == "darwin":
      if os.path.isfile(cls._AFPLAY_PATH) and os.access(cls._AFPLAY_PATH, os.X_OK):
        return ([cls._AFPLAY_PATH], cls._MACOS_LATENCY_SEC)
      afplay = shutil.which("afplay")
      if afplay:
        return ([afplay], cls._MACOS_LATENCY_SEC)

    ffplay = shutil.which("ffplay")
    if ffplay:
      return ([ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet"], cls._FFPLAY_LATENCY_SEC)
    return (None, 0.0)

  @property
  def available(self) -> bool:
    return bool(self._playerCmd and self._ffmpegCmd)

  def start(self) -> bool:
    with self._lock:
      if self._proc is not None and self._proc.poll() is None:
        return True

      if not self.available or not os.path.isfile(self._audioPath):
        return False

      self._cleanupUnlocked()

      try:
        tempDir = tempfile.TemporaryDirectory(prefix="maten_preview_")
        self._tempDir = tempDir
        wavPath = os.path.join(tempDir.name, "preview.wav")

        ffmpegArgs: list[str] = [self._ffmpegCmd, "-y", "-loglevel", "error"]  # type: ignore[list-item]
        if self._startSec > 0.0:
          ffmpegArgs.extend(["-ss", f"{self._startSec:.6f}"])
        ffmpegArgs.extend(["-protocol_whitelist", "file", "-i", os.path.abspath(self._audioPath)])
        if self._durationSec > 0.0:
          ffmpegArgs.extend(["-t", f"{self._durationSec:.6f}"])
        ffmpegArgs.extend(["-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", wavPath])

        subprocess.run(
          ffmpegArgs,
          stdin=subprocess.DEVNULL,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.PIPE,
          check=True,
          timeout=30.0,
        )

        if not os.path.isfile(wavPath):
          self._cleanupUnlocked()
          return False

        playerArgs = [*self._playerCmd, wavPath]  # type: ignore[misc]
        self._proc = subprocess.Popen(
          playerArgs,
          stdin=subprocess.DEVNULL,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
        )
        self._startTime = time.monotonic()

        if not self._atexitRegistered:
          atexit.register(self.stop)
          self._atexitRegistered = True

        return True
      except (OSError, subprocess.SubprocessError):
        self._cleanupUnlocked()
        return False

  def elapsed(self) -> float:
    with self._lock:
      if self._startTime is None:
        return 0.0
      return max(0.0, time.monotonic() - self._startTime - self._latencyOffsetSec)

  def stop(self) -> None:
    with self._lock:
      self._cleanupUnlocked()

  def _cleanupUnlocked(self) -> None:
    proc = self._proc
    self._proc = None
    self._startTime = None

    if proc is not None:
      try:
        if proc.poll() is None:
          proc.terminate()
          try:
            proc.wait(timeout=2.0)
          except subprocess.TimeoutExpired:
            proc.kill()
            try:
              proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
              pass
      except OSError:
        pass

    tempDir = self._tempDir
    self._tempDir = None
    if tempDir is not None:
      try:
        tempDir.cleanup()
      except OSError:
        pass

  def __enter__(self) -> AudioPreviewPlayer:
    self.start()
    return self

  def __exit__(
    self,
    excType: type[BaseException] | None,
    excVal: BaseException | None,
    excTb: TracebackType | None,
  ) -> None:
    self.stop()
