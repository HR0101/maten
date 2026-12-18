"""入力動画のメタデータ取得、黒帯検出、カット検出、出力尺合わせ読み込みを行う。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import sys
from typing import Any

import cv2
import numpy as np

from .config import Config
from .errors import VideoError

MAX_WIDTH = 7680
MAX_HEIGHT = 4320
MAX_PIXELS = MAX_WIDTH * MAX_HEIGHT
MAX_FPS = 240.0
MIN_FPS = 0.1
MAX_FRAMES = 500_000
DEFAULT_FPS = 30.0
ACTIVE_AREA_SAMPLES = 16
ACTIVE_AREA_THRESHOLD = 8.0


@dataclass(frozen=True)
class VideoInfo:
  path: str
  width: int
  height: int
  fps: float
  frameCount: int

  @property
  def duration(self) -> float:
    if self.fps <= 0.0:
      return 0.0
    return float(self.frameCount) / self.fps


@dataclass(frozen=True)
class ClipRange:
  start: int
  end: int

  @property
  def count(self) -> int:
    return max(0, self.end - self.start)


def probeVideo(path: str) -> VideoInfo:
  """動画ファイルを検査して解像度・FPS・フレーム数を返す。異常値や Media Bomb は VideoError。"""
  cap = cv2.VideoCapture(str(path))
  if not cap.isOpened():
    raise VideoError(f"動画を開けません: {path}")
  try:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rawFps = float(cap.get(cv2.CAP_PROP_FPS))
    frameCount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  finally:
    cap.release()

  if width <= 0 or height <= 0:
    raise VideoError(f"動画の解像度が不正です: {width}x{height} ({path})")
  if width > MAX_WIDTH or height > MAX_HEIGHT or (width * height) > MAX_PIXELS:
    raise VideoError(
      f"動画の解像度 {width}x{height} が上限 ({MAX_WIDTH}x{MAX_HEIGHT}) を超えています: {path}"
    )

  if not math.isfinite(rawFps) or rawFps < MIN_FPS or rawFps > MAX_FPS:
    print(
      f"[warn] 異常な FPS ({rawFps}) を検出したため {DEFAULT_FPS} fps にフォールバックします: {path}",
      file=sys.stderr,
    )
    fps = DEFAULT_FPS
  else:
    fps = rawFps

  if frameCount <= 0:
    raise VideoError(f"フレーム数が不正です ({frameCount}): {path}")
  if frameCount > MAX_FRAMES:
    raise VideoError(
      f"フレーム数 {frameCount} が上限 ({MAX_FRAMES}) を超えています: {path}"
    )

  return VideoInfo(
    path=str(path),
    width=width,
    height=height,
    fps=fps,
    frameCount=frameCount,
  )


def targetSize(info: VideoInfo, width: int = 0) -> tuple[int, int]:
  """出力解像度 (偶数の幅, 偶数の高さ) を計算する。"""
  srcW = max(2, int(info.width))
  srcH = max(2, int(info.height))
  if width <= 0 or width == srcW:
    return (max(2, srcW & ~1), max(2, srcH & ~1))
  scale = float(width) / float(srcW)
  outW = max(2, int(round(width)) & ~1)
  outH = max(2, int(round(srcH * scale)) & ~1)
  return (outW, outH)


def resolveClip(
  info: VideoInfo,
  videoStart: float = 0.0,
  videoEnd: float = 0.0,
  cutThreshold: float = 0.03,
) -> ClipRange:
  """videoStart / videoEnd (秒) から有効フレーム範囲 ClipRange(start, end) を決める。"""
  del cutThreshold
  if info.frameCount <= 0:
    raise VideoError("動画にフレームが含まれていません")

  fps = info.fps if (math.isfinite(info.fps) and info.fps > 0.0) else DEFAULT_FPS
  startSec = max(0.0, float(videoStart))
  if not math.isfinite(startSec):
    raise VideoError(f"videoStart が不正です: {videoStart}")

  startFrame = max(0, min(info.frameCount - 1, int(math.floor(startSec * fps))))

  if videoEnd <= 0.0:
    endFrame = info.frameCount
  else:
    endSec = float(videoEnd)
    if not math.isfinite(endSec) or endSec <= startSec:
      raise VideoError(f"videoEnd ({videoEnd}) は videoStart ({startSec}) より後にしてください")
    endFrame = max(startFrame + 1, min(info.frameCount, int(math.ceil(endSec * fps))))

  return ClipRange(start=startFrame, end=endFrame)


def detectActiveArea(
  info: VideoInfo,
  size: tuple[int, int],
  clip: ClipRange,
) -> tuple[int, int, int, int] | None:
  """上下左右の黒帯を除いた有効領域 (x0, y0, x1, y1) を出力解像度基準で返す。全黒なら None。"""
  if clip.count <= 0:
    return None

  cap = cv2.VideoCapture(str(info.path))
  if not cap.isOpened():
    return None

  outW, outH = max(2, int(size[0])), max(2, int(size[1]))
  rowMax: np.ndarray | None = None
  colMax: np.ndarray | None = None
  expectedShape: tuple[int, int] | None = None

  try:
    steps = max(1, min(ACTIVE_AREA_SAMPLES, clip.count))
    if steps == 1:
      indices = [clip.start]
    else:
      indices = sorted({
        clip.start + int(round(i * (clip.count - 1) / (steps - 1)))
        for i in range(steps)
      })

    for idx in indices:
      cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
      ok, frame = cap.read()
      if not ok or frame is None:
        continue
      h, w = frame.shape[:2]
      if h <= 0 or w <= 0:
        continue

      if expectedShape is None:
        expectedShape = (h, w)
        rowMax = np.zeros(h, dtype=np.float32)
        colMax = np.zeros(w, dtype=np.float32)
      elif (h, w) != expectedShape:
        continue

      gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
      rowMax = np.maximum(rowMax, gray.max(axis=1))
      colMax = np.maximum(colMax, gray.max(axis=0))
  finally:
    cap.release()

  if rowMax is None or colMax is None or expectedShape is None:
    return None

  activeRows = np.where(rowMax > ACTIVE_AREA_THRESHOLD)[0]
  activeCols = np.where(colMax > ACTIVE_AREA_THRESHOLD)[0]
  if activeRows.size == 0 or activeCols.size == 0:
    return None

  srcH, srcW = expectedShape
  y0 = int(activeRows[0])
  y1 = int(activeRows[-1]) + 1
  x0 = int(activeCols[0])
  x1 = int(activeCols[-1]) + 1
  if (x1 - x0) < 2 or (y1 - y0) < 2:
    return None

  sx = float(outW) / float(srcW)
  sy = float(outH) / float(srcH)
  ox0 = max(0, min(outW - 1, int(math.floor(x0 * sx))))
  oy0 = max(0, min(outH - 1, int(math.floor(y0 * sy))))
  ox1 = max(ox0 + 1, min(outW, int(math.ceil(x1 * sx))))
  oy1 = max(oy0 + 1, min(outH, int(math.ceil(y1 * sy))))
  return (ox0, oy0, ox1, oy1)


def _thumbnail(frame: np.ndarray, size: tuple[int, int] = (64, 36)) -> tuple[np.ndarray, float]:
  small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
  gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
  mean = float(gray.mean())
  std = float(gray.std())
  if std < 0.02:
    return gray, std
  return (gray - mean) / std, std


def _frameDiff(a: tuple[np.ndarray, float], b: tuple[np.ndarray, float]) -> float:
  thumbA, stdA = a
  thumbB, stdB = b
  if stdA < 0.02 or stdB < 0.02:
    rawA = thumbA if stdA < 0.02 else np.clip(thumbA * 0.1 + 0.5, 0.0, 1.0)
    rawB = thumbB if stdB < 0.02 else np.clip(thumbB * 0.1 + 0.5, 0.0, 1.0)
    return float(np.mean(np.abs(rawA - rawB)))
  return float(np.mean(np.abs(thumbA - thumbB))) * 0.15


def _cutsBetween(
  thumbs: list[tuple[int, tuple[np.ndarray, float]]],
  cutThreshold: float = 0.03,
  dissolveWindow: int = 10,
) -> list[int]:
  if len(thumbs) < 2 or cutThreshold <= 0.0:
    return []

  cuts: list[int] = []
  anchorQueue: deque[tuple[int, tuple[np.ndarray, float]]] = deque(maxlen=dissolveWindow)
  anchorQueue.append(thumbs[0])

  n = len(thumbs)
  i = 1
  while i < n:
    idxCurr, thumbCurr = thumbs[i]
    _, thumbPrev = thumbs[i - 1]
    diffPrev = _frameDiff(thumbPrev, thumbCurr)

    isHardCut = False
    if diffPrev > cutThreshold:
      if i + 1 < n:
        _, thumbNext = thumbs[i + 1]
        diffReturn = _frameDiff(thumbPrev, thumbNext)
        diffOut = _frameDiff(thumbCurr, thumbNext)
        if diffOut > cutThreshold and diffReturn <= cutThreshold:
          anchorQueue.append(thumbs[i + 1])
          i += 2
          continue
      isHardCut = True

    isDissolveCut = False
    if not isHardCut and len(anchorQueue) >= dissolveWindow:
      _, anchorThumb = anchorQueue[0]
      if _frameDiff(anchorThumb, thumbCurr) > (2.5 * cutThreshold):
        isDissolveCut = True

    if isHardCut or isDissolveCut:
      cuts.append(idxCurr)
      anchorQueue.clear()

    anchorQueue.append(thumbs[i])
    i += 1

  return cuts


def scanShots(
  info: VideoInfo,
  clip: ClipRange,
  threshold: float = 0.03,
  sampleStep: int = 1,
) -> list[tuple[int, int]]:
  """クリップ内のショット境界を検出し、[(start, end), ...] を返す。"""
  if clip.count <= 0:
    return []
  if clip.count == 1 or threshold <= 0.0:
    return [(clip.start, clip.end)]

  step = max(1, int(sampleStep))
  cap = cv2.VideoCapture(str(info.path))
  if not cap.isOpened():
    return [(clip.start, clip.end)]

  thumbs: list[tuple[int, tuple[np.ndarray, float]]] = []
  try:
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(clip.start))
    idx = clip.start
    while idx < clip.end:
      ok, frame = cap.read()
      if not ok or frame is None:
        break
      if (idx - clip.start) % step == 0:
        thumbs.append((idx, _thumbnail(frame)))
      idx += 1
  finally:
    cap.release()

  if len(thumbs) < 2:
    return [(clip.start, clip.end)]

  cuts = _cutsBetween(thumbs, cutThreshold=threshold)
  if not cuts:
    return [(clip.start, clip.end)]

  shots: list[tuple[int, int]] = []
  prevStart = clip.start
  for cutIdx in cuts:
    if prevStart < cutIdx < clip.end:
      shots.append((prevStart, cutIdx))
      prevStart = cutIdx
  if prevStart < clip.end:
    shots.append((prevStart, clip.end))
  return shots or [(clip.start, clip.end)]


class VideoSource:
  """出力フレーム番号に応じて映像フレームを供給する（edit / stretch / loop / none 対応）。"""

  def __init__(
    self,
    info: VideoInfo,
    clip: ClipRange,
    size: tuple[int, int],
    outFps: float,
    fitCount: int,
    cfg: Config,
    plan: list[Any] | None = None,
  ) -> None:
    if clip.count <= 0:
      raise VideoError(f"ClipRange に有効なフレームがありません: {clip}")

    self.info = info
    self.clip = clip
    self.size = (max(2, int(size[0])), max(2, int(size[1])))
    self.outFps = float(outFps) if outFps > 0.0 else DEFAULT_FPS
    self.fitCount = max(1, int(fitCount))
    self.cfg = cfg
    self.fitMode = str(getattr(cfg, "fitMode", "edit"))
    self.stretchBlend = bool(getattr(cfg, "stretchBlend", True))
    self.cutThreshold = float(getattr(cfg, "cutThreshold", 0.03))
    self.plan = list(plan) if plan is not None else []

    self._cap = cv2.VideoCapture(str(info.path))
    if not self._cap.isOpened():
      raise VideoError(f"動画ソースを開けません: {info.path}")

    self._outIndex = 0
    self._cursor = -1
    self._lastIdx = -1
    self._lastFrame: np.ndarray | None = None
    self._prevThumb: tuple[np.ndarray, float] | None = None
    self._segIdx = 0

  def __enter__(self) -> VideoSource:
    return self

  def __exit__(self, excType: Any, excVal: Any, excTb: Any) -> None:
    self.release()

  def release(self) -> None:
    if self._cap is not None:
      self._cap.release()
      self._cap = None

  def _sourcePosition(self, outIndex: int) -> float | None:
    count = max(1, self.clip.count)

    if self.fitMode == "none":
      if outIndex < 0 or outIndex >= self.clip.count:
        return None
      return float(self.clip.start + outIndex)

    if self.fitMode == "loop":
      rel = float(outIndex) % float(count)
      return float(self.clip.start) + rel

    if self.fitMode == "stretch":
      fit = max(1, self.fitCount)
      if fit <= 1 or count <= 1:
        return float(self.clip.start)
      ratio = max(0.0, min(1.0, float(outIndex) / float(fit - 1)))
      return float(self.clip.start) + ratio * float(count - 1)

    if self.fitMode == "edit" and self.plan:
      while self._segIdx + 1 < len(self.plan) and outIndex >= self.plan[self._segIdx].endFrame:
        self._segIdx += 1
      while self._segIdx > 0 and outIndex < self.plan[self._segIdx].startFrame:
        self._segIdx -= 1
      seg = self.plan[self._segIdx]
      local = max(0, outIndex - seg.startFrame)
      srcSpan = max(1, seg.sourceEnd - seg.sourceStart)
      pos = seg.sourceStart + (local % srcSpan)
      return float(max(self.clip.start, min(self.clip.end - 1, pos)))

    rel = max(0, min(count - 1, outIndex))
    return float(self.clip.start + rel)

  def _readAt(self, index: int) -> np.ndarray | None:
    if self._cap is None:
      return None
    targetIdx = max(self.clip.start, min(self.clip.end - 1, int(index)))

    if targetIdx == self._lastIdx and self._lastFrame is not None:
      return self._lastFrame

    if targetIdx != self._cursor:
      if 0 <= self._cursor < targetIdx and (targetIdx - self._cursor) <= 8:
        while self._cursor < targetIdx:
          ok, _ = self._cap.read()
          if not ok:
            break
          self._cursor += 1
      else:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(targetIdx))
        self._cursor = targetIdx

    ok, frame = self._cap.read()
    if ok and frame is not None:
      self._cursor = targetIdx + 1
      rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      if (rgb.shape[1], rgb.shape[0]) != self.size:
        rgb = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA)
      self._lastIdx = targetIdx
      self._lastFrame = rgb
      return rgb

    return self._lastFrame

  def seekOutput(self, outIndex: int) -> None:
    self._outIndex = max(0, int(outIndex))
    pos = self._sourcePosition(self._outIndex)
    if pos is None:
      return
    index = max(self.clip.start, min(self.clip.end - 1, int(math.floor(pos))))
    if self._cap is not None:
      self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(index))
      self._cursor = index

  def read(self) -> tuple[np.ndarray | None, bool]:
    pos = self._sourcePosition(self._outIndex)
    if pos is None:
      return None, False

    prevSegIdx = self._segIdx
    idx0 = max(self.clip.start, min(self.clip.end - 1, int(math.floor(pos))))
    frame0 = self._readAt(idx0)
    if frame0 is None:
      return None, False

    outFrame = frame0
    if self.fitMode == "stretch" and self.stretchBlend:
      frac = pos - math.floor(pos)
      if frac > 0.01 and idx0 + 1 < self.clip.end:
        frame1 = self._readAt(idx0 + 1)
        if frame1 is not None:
          outFrame = cv2.addWeighted(frame0, 1.0 - frac, frame1, frac, 0.0)

    isCut = False
    if self.fitMode == "edit" and self.plan and self._segIdx != prevSegIdx and self._outIndex > 0:
      isCut = True
    elif self.cutThreshold > 0.0:
      thumb = _thumbnail(cv2.cvtColor(outFrame, cv2.COLOR_RGB2BGR))
      if self._prevThumb is not None and _frameDiff(self._prevThumb, thumb) > self.cutThreshold:
        isCut = True
      self._prevThumb = thumb

    self._outIndex += 1
    return outFrame, isCut
