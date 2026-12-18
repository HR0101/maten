"""全モジュールを繋ぎ、音声解析・映像シーク・線分追跡・GL描画・FFmpeg書き出し/音声付きプレビューを実行する。"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from . import anim, audio, edit, lines, music, render, video
from .config import Config
from .errors import ConfigError, EncodeError

_ALLOWED_AUDIO_EXTS = frozenset({
  ".wav", ".mp3", ".aac", ".flac", ".m4a", ".ogg", ".opus", ".wma", ".aiff",
})
_ALLOWED_OUT_EXTS = frozenset({".mp4", ".mov", ".mkv"})
_CLOSE_TIMEOUT_SEC = 60.0
_TERM_GRACE_SEC = 5.0
_MAX_STDERR_BYTES = 65536
_MAX_SYNC_SKIP_FRAMES = 8


def _validateLocalInput(path: str, allowedExts: frozenset[str] | None = None) -> str:
  if not isinstance(path, str) or not path.strip():
    raise ConfigError("入力パスが空です")
  try:
    resolved = Path(path).resolve(strict=True)
  except (OSError, RuntimeError) as exc:
    raise ConfigError(f"入力ファイルにアクセスできません: {path}") from exc
  if not resolved.is_file():
    raise ConfigError(f"入力パスが通常ファイルではありません: {path}")
  if allowedExts is not None and resolved.suffix.lower() not in allowedExts:
    raise ConfigError(f"未対応の入力ファイル拡張子です: {resolved.suffix}")
  return str(resolved)


def _validateOutputPath(path: str) -> str:
  if not isinstance(path, str) or not path.strip():
    raise ConfigError("出力パスが空です")
  raw = Path(path)
  if raw.is_symlink():
    raise ConfigError(f"出力パスにシンボリックリンクは指定できません: {path}")
  if raw.suffix.lower() not in _ALLOWED_OUT_EXTS:
    raise ConfigError(
      f"未対応の出力拡張子 '{raw.suffix}' です（許可: {', '.join(sorted(_ALLOWED_OUT_EXTS))}）"
    )
  try:
    parentResolved = raw.parent.resolve(strict=False)
  except (OSError, RuntimeError) as exc:
    raise ConfigError(f"出力先ディレクトリが不正です: {path}") from exc
  candidate = parentResolved / raw.name
  if candidate.exists() and candidate.is_symlink():
    raise ConfigError(f"既存の出力先がシンボリックリンクです: {path}")
  return os.path.abspath(str(candidate))


def _fpsText(fps: float) -> str:
  if not math.isfinite(fps) or fps <= 0.0:
    raise ConfigError(f"FPS が不正です: {fps}")
  return f"{fps:.6f}".rstrip("0").rstrip(".")


def _ffmpegCommand(
  exe: str,
  cfg: Config,
  width: int,
  height: int,
  fps: float,
) -> list[str]:
  if not exe or not isinstance(exe, str):
    raise EncodeError("ffmpeg 実行ファイルパスが見つかりません")
  if width <= 0 or height <= 0 or (width % 2) != 0 or (height % 2) != 0:
    raise EncodeError(f"出力解像度は正の偶数である必要があります: {width}x{height}")

  start = float(getattr(cfg, "start", 0.0))
  if not math.isfinite(start) or start < 0.0:
    raise ConfigError(f"start が不正です: {start}")

  safeAudio = _validateLocalInput(cfg.audio, _ALLOWED_AUDIO_EXTS)
  safeOut = _validateOutputPath(cfg.out)

  crf = str(int(getattr(cfg, "crf", 16)))
  preset = str(getattr(cfg, "x264Preset", "slow"))

  return [
    exe,
    "-y",
    "-hide_banner",
    "-loglevel",
    "error",
    "-protocol_whitelist",
    "pipe",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-s",
    f"{width}x{height}",
    "-r",
    _fpsText(fps),
    "-i",
    "pipe:0",
    "-protocol_whitelist",
    "file",
    "-ss",
    f"{start:.6f}",
    "-i",
    safeAudio,
    "-map",
    "0:v:0",
    "-map",
    "1:a:0",
    "-vf",
    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    "-c:v",
    "libx264",
    "-preset",
    preset,
    "-crf",
    crf,
    "-pix_fmt",
    "yuv420p",
    "-c:a",
    "aac",
    "-b:a",
    "192k",
    "-shortest",
    safeOut,
  ]


class Encoder:
  def __init__(self, cmd: list[str]) -> None:
    self.cmd = list(cmd)
    self.errLog = tempfile.TemporaryFile()
    self._closed = False
    try:
      self.proc = subprocess.Popen(
        self.cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=self.errLog,
      )
    except OSError as exc:
      self.errLog.close()
      raise EncodeError(f"ffmpeg を起動できませんでした: {exc}") from exc

  def __enter__(self) -> Encoder:
    return self

  def __exit__(self, excType: Any, excVal: Any, excTb: Any) -> None:
    self.close(check=(excType is None))

  def _readStderr(self) -> str:
    try:
      self.errLog.seek(0)
      raw = self.errLog.read(_MAX_STDERR_BYTES)
      return raw.decode("utf-8", errors="replace").strip()
    except OSError:
      return ""

  def writeFrame(self, frame: np.ndarray) -> None:
    if self._closed or self.proc.stdin is None:
      raise EncodeError("Encoder は既に閉じられています")
    buf = np.ascontiguousarray(frame, dtype=np.uint8)
    try:
      self.proc.stdin.write(buf.tobytes())
    except (BrokenPipeError, OSError) as exc:
      errText = self._readStderr()
      detail = f": {errText}" if errText else ""
      raise EncodeError(f"ffmpeg パイプへの書き込みに失敗しました{detail}") from exc

  def close(self, check: bool = True) -> None:
    if self._closed:
      return
    self._closed = True
    try:
      if self.proc.stdin is not None and not self.proc.stdin.closed:
        try:
          self.proc.stdin.close()
        except (BrokenPipeError, OSError):
          pass

      try:
        returncode = self.proc.wait(timeout=_CLOSE_TIMEOUT_SEC)
      except subprocess.TimeoutExpired as exc:
        self.proc.terminate()
        try:
          self.proc.wait(timeout=_TERM_GRACE_SEC)
        except subprocess.TimeoutExpired:
          self.proc.kill()
          try:
            self.proc.wait(timeout=_TERM_GRACE_SEC)
          except subprocess.TimeoutExpired:
            pass
        if check:
          errText = self._readStderr()
          detail = f": {errText}" if errText else ""
          raise EncodeError(f"ffmpeg の終了待機がタイムアウトしました{detail}") from exc
        return

      if check and returncode != 0:
        errText = self._readStderr()
        detail = f": {errText}" if errText else ""
        raise EncodeError(f"ffmpeg が終了コード {returncode} で失敗しました{detail}")
    finally:
      try:
        self.errLog.close()
      except OSError:
        pass


def _outputRange(cfg: Config, audioDuration: float, fps: float) -> tuple[int, int, int]:
  if not math.isfinite(audioDuration) or audioDuration <= 0.0:
    raise ConfigError(f"音源の長さが不正です: {audioDuration}")
  if not math.isfinite(fps) or fps <= 0.0:
    raise ConfigError(f"FPS が不正です: {fps}")

  start = float(getattr(cfg, "start", 0.0))
  if not math.isfinite(start) or start < 0.0:
    raise ConfigError(f"start が不正です: {start}")
  if start >= audioDuration:
    raise ConfigError(f"start ({start}s) が音源の長さ ({audioDuration:.2f}s) 以上です")

  durVal = float(getattr(cfg, "duration", 0.0))
  if not math.isfinite(durVal) or durVal < 0.0:
    raise ConfigError(f"duration が不正です: {durVal}")
  endTime = min(audioDuration, start + durVal) if durVal > 0.0 else audioDuration

  startFrame = int(round(start * fps))
  endFrame = int(round(endTime * fps))
  frameCount = endFrame - startFrame
  if frameCount <= 0:
    raise ConfigError(f"出力フレーム範囲が空です (startFrame={startFrame}, endFrame={endFrame})")
  return startFrame, endFrame, frameCount


def _describeFit(clipLength: float, targetLength: float) -> str:
  if not math.isfinite(clipLength) or clipLength <= 0.0:
    return "invalid(0.00x)"
  if not math.isfinite(targetLength) or targetLength <= 0.0:
    return "invalid(0.00x)"
  ratio = targetLength / clipLength
  return f"{ratio:.2f}x ({clipLength:.2f}s -> {targetLength:.2f}s)"


def _fadeAt(t: float, start: float, end: float, fadeIn: float, fadeOut: float) -> float:
  if not (math.isfinite(t) and math.isfinite(start) and math.isfinite(end)):
    return 0.0
  if t < start or t > end:
    return 0.0
  alpha = 1.0
  if math.isfinite(fadeIn) and fadeIn > 0.0:
    alpha = min(alpha, (t - start) / fadeIn)
  if math.isfinite(fadeOut) and fadeOut > 0.0:
    alpha = min(alpha, (end - t) / fadeOut)
  return max(0.0, min(1.0, alpha))


def _renderFrame(
  renderer: render.BaseRenderer,
  frameRgb: np.ndarray,
  tracks: list[lines.Track],
  t: float,
  ana: audio.Analysis,
  structure: music.Structure,
  cfg: Config,
  size: tuple[int, int],
  fade: float,
) -> np.ndarray:
  intensity = structure.intensityAt(t)
  accent = structure.accentAt(t)
  flash = structure.flashAt(t) * float(getattr(cfg, "flashAmount", 0.45))
  beatVal = float(anim.beatEnvelope(t, ana.beats, cfg)[0])
  zoom = beatVal * float(getattr(cfg, "zoomAmt", 0.012)) * (1.0 + accent * 0.5)

  faces, lineInsts = anim.buildInstances(
    tracks=tracks,
    t=t,
    ana=ana,
    cfg=cfg,
    size=size,
    rgb=frameRgb,
    intensity=intensity,
    accent=accent,
  )
  return renderer.draw(
    frameRgb=frameRgb,
    faces=faces,
    lines=lineInsts,
    zoom=zoom,
    beat=beatVal,
    intensity=intensity,
    time=t,
    flash=flash,
    fade=fade,
  )


def run(cfg: Config, preview: bool = False, useAudio: bool = True) -> None:
  safeAudio = _validateLocalInput(cfg.audio, _ALLOWED_AUDIO_EXTS)
  safeVideo = _validateLocalInput(cfg.video)

  ana = audio.analyze(safeAudio, bpm=cfg.bpm, subdiv=cfg.subdiv)
  structure = music.analyzeStructure(ana)

  videoInfo = video.probeVideo(safeVideo)
  fps = float(cfg.fps) if cfg.fps > 0.0 else videoInfo.fps
  startFrame, endFrame, frameCount = _outputRange(cfg, ana.duration, fps)

  size = video.targetSize(videoInfo, cfg.width)
  clip = video.resolveClip(videoInfo, cfg.videoStart, cfg.videoEnd, cfg.cutThreshold)
  activeArea = video.detectActiveArea(videoInfo, size, clip) if cfg.autoLetterbox else None

  plan: list[edit.Segment] = []
  if cfg.fitMode == "edit":
    shots = video.scanShots(videoInfo, clip, cfg.cutThreshold)
    plan = edit.buildEditPlan(structure, shots, fps, frameCount)
    print(f"[edit] {edit.describePlan(plan, fps)}")

  clipSec = float(clip.count) / max(0.1, videoInfo.fps)
  targetSec = float(frameCount) / fps
  print(f"[fit] {cfg.fitMode}: {_describeFit(clipSec, targetSec)} | {size[0]}x{size[1]} @ {fps:.2f}fps")

  source = video.VideoSource(videoInfo, clip, size, fps, frameCount, cfg, plan=plan)
  tracker = lines.LineTracker(cfg, size, activeArea=activeArea)
  renderer = render.Renderer(size[0], size[1], cfg)

  try:
    if preview:
      _runPreviewLoop(
        cfg=cfg,
        safeAudio=safeAudio,
        source=source,
        tracker=tracker,
        renderer=renderer,
        ana=ana,
        structure=structure,
        size=size,
        fps=fps,
        frameCount=frameCount,
        useAudio=useAudio,
      )
      return

    exe = shutil.which("ffmpeg")
    if not exe:
      raise EncodeError("ffmpeg が PATH に見つかりません")

    cmd = _ffmpegCommand(exe, cfg, size[0], size[1], fps)
    fadeIn = float(cfg.fadeIn)
    fadeOut = float(cfg.fadeOut)
    outStart = float(cfg.start)
    outEnd = outStart + (float(frameCount) / fps)

    with Encoder(cmd) as encoder:
      for idx in tqdm(range(frameCount), desc="rendering", unit="f"):
        frameRgb, cut = source.read()
        if frameRgb is None:
          break
        t = outStart + (float(idx) / fps) + float(cfg.beatOffset)
        gray = cv2.cvtColor(frameRgb, cv2.COLOR_RGB2GRAY)
        tracks = tracker.update(gray, cut=cut)
        fade = _fadeAt(outStart + (float(idx) / fps), outStart, outEnd, fadeIn, fadeOut)
        outRgb = _renderFrame(renderer, frameRgb, tracks, t, ana, structure, cfg, size, fade)
        encoder.writeFrame(outRgb)
    print(f"[done] {cfg.out}")
  finally:
    renderer.release()
    source.release()


def _runPreviewLoop(
  cfg: Config,
  safeAudio: str,
  source: video.VideoSource,
  tracker: lines.LineTracker,
  renderer: render.BaseRenderer,
  ana: audio.Analysis,
  structure: music.Structure,
  size: tuple[int, int],
  fps: float,
  frameCount: int,
  useAudio: bool,
) -> None:
  player: Any = None
  outStart = float(cfg.start)
  durSec = float(frameCount) / fps
  if useAudio:
    try:
      from .preview import AudioPreviewPlayer

      candidate = AudioPreviewPlayer(safeAudio, startSec=outStart, durationSec=durSec)
      if candidate.available:
        player = candidate
    except ImportError:
      player = None

  fadeIn = float(cfg.fadeIn)
  fadeOut = float(cfg.fadeOut)
  outEnd = outStart + durSec
  framePeriod = 1.0 / fps

  try:
    if player is not None:
      player.start()
    wallStart = time.monotonic()

    idx = 0
    while idx < frameCount:
      frameRgb, cut = source.read()
      if frameRgb is None:
        break

      t = outStart + (float(idx) / fps)
      gray = cv2.cvtColor(frameRgb, cv2.COLOR_RGB2GRAY)
      tracks = tracker.update(gray, cut=cut)

      elapsed = float(player.elapsed()) if player is not None else (time.monotonic() - wallStart)
      lag = elapsed - (t - outStart)
      if lag > framePeriod:
        skipped = 0
        while lag > framePeriod and skipped < _MAX_SYNC_SKIP_FRAMES and (idx + 1) < frameCount:
          nextFrame, nextCut = source.read()
          if nextFrame is None:
            frameRgb = None
            break
          idx += 1
          skipped += 1
          t = outStart + (float(idx) / fps)
          gray = cv2.cvtColor(nextFrame, cv2.COLOR_RGB2GRAY)
          tracks = tracker.update(gray, cut=nextCut)
          frameRgb = nextFrame
          elapsed = float(player.elapsed()) if player is not None else (time.monotonic() - wallStart)
          lag = elapsed - (t - outStart)
        if frameRgb is None:
          break

      fade = _fadeAt(t, outStart, outEnd, fadeIn, fadeOut)
      outRgb = _renderFrame(
        renderer, frameRgb, tracks, t + float(cfg.beatOffset), ana, structure, cfg, size, fade
      )
      bgr = cv2.cvtColor(outRgb, cv2.COLOR_RGB2BGR)
      cv2.imshow("maten preview", bgr)

      elapsedAfter = float(player.elapsed()) if player is not None else (time.monotonic() - wallStart)
      aheadMs = int(round(((t - outStart) - elapsedAfter) * 1000.0))
      waitMs = max(1, min(aheadMs, 50)) if aheadMs > 0 else 1
      key = cv2.waitKey(waitMs) & 0xFF
      if key in (ord("q"), 27):
        break
      idx += 1
  finally:
    if player is not None:
      try:
        player.stop()
      except Exception:
        pass
    cv2.destroyAllWindows()
