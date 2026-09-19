"""入力動画を出力の尺・フレームレートに合わせて 1 フレームずつ供給する。

fitMode:
  stretch … 映像全体を音源の長さへ時間伸縮する（間のフレームは隣接フレームのクロスフェードで補う）
  loop    … 元の速度で再生し、終わったら先頭へ戻る
  none    … 元の速度で再生し、終わったらそこで打ち切る

あわせてシーンチェンジ（カット）を検出し、線分追跡をリセットすべきフレームを知らせる。
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np

from .errors import VideoError

DEFAULT_FPS = 30.0            # fps を取得できない動画で使う値
THUMB_SIZE = (64, 36)         # カット判定用の縮小画像 (幅, 高さ)
BLEND_EPS = 1e-3              # これ未満の端数はブレンドせず手前のフレームをそのまま使う
NEAREST_SWITCH = 0.5          # 最近傍選択で次のフレームへ切り替える端数
LETTERBOX_SAMPLES = 12        # 黒帯検出で見るフレーム数
LETTERBOX_LUMA = 24           # これ未満の輝度しか現れない行・列を黒帯とみなす (0..255)
LETTERBOX_MIN_ACTIVE = 0.5    # 有効領域がこの割合より狭ければ検出失敗とみなす


@dataclass
class VideoInfo:
  path: str
  width: int
  height: int
  fps: float
  frameCount: int

  @property
  def duration(self) -> float:
    return self.frameCount / self.fps


def _warn(message: str) -> None:
  """警告を標準エラーへ出す。"""
  print(f"[warn] {message}", file=sys.stderr)


def _openCapture(path: str) -> cv2.VideoCapture:
  """動画を開く。開けなければ VideoError。"""
  if not os.path.isfile(path):
    raise VideoError(f"動画が見つかりません: {path}")
  cap = cv2.VideoCapture(path)
  if not cap.isOpened():
    raise VideoError(f"動画を開けません（未対応のコーデックの可能性があります）: {path}")
  return cap


def probeVideo(path: str) -> VideoInfo:
  """解像度・fps・フレーム数を調べる。"""
  cap = _openCapture(path)
  try:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frameCount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  finally:
    cap.release()
  if width <= 0 or height <= 0:
    raise VideoError(f"動画の解像度を取得できません: {path}")
  if frameCount <= 0:
    raise VideoError(f"動画のフレーム数を取得できません: {path}")
  if not math.isfinite(fps) or fps <= 0.0:
    _warn(f"動画の fps を取得できないため {DEFAULT_FPS} とみなします: {path}")
    fps = DEFAULT_FPS
  return VideoInfo(path=path, width=width, height=height, fps=fps, frameCount=frameCount)


def _floorEven(value: float) -> int:
  """偶数に切り下げる（最小 2）。"""
  return max(2, int(value // 2) * 2)


def targetSize(info: VideoInfo, width: int) -> tuple[int, int]:
  """出力解像度を決める。libx264 (yuv420p) の制約で幅・高さとも偶数にそろえる。"""
  if width and width != info.width:
    return _floorEven(width), _floorEven(info.height * width / info.width)
  return _floorEven(info.width), _floorEven(info.height)


def _activeSpan(profile: np.ndarray) -> tuple[int, int]:
  """行（列）ごとの最大輝度から、両端の黒帯を除いた範囲 [start, end) を返す。"""
  lit = np.flatnonzero(profile >= LETTERBOX_LUMA)
  if lit.size == 0:
    return 0, profile.size
  return int(lit[0]), int(lit[-1]) + 1


def detectActiveArea(info: VideoInfo, size: tuple[int, int]) -> tuple[float, float, float, float] | None:
  """映像全体から数フレームを抜き出して黒帯を検出し、有効領域 (x0, y0, x1, y1) を出力座標で返す。

  黒帯が無い、または検出に失敗したときは None を返す。
  """
  cap = _openCapture(info.path)
  rowMax = np.zeros(info.height, np.uint8)
  colMax = np.zeros(info.width, np.uint8)
  try:
    for k in range(LETTERBOX_SAMPLES):
      cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * info.frameCount / LETTERBOX_SAMPLES))
      ok, frame = cap.read()
      if not ok:
        continue
      gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
      rowMax = np.maximum(rowMax, gray.max(axis=1))
      colMax = np.maximum(colMax, gray.max(axis=0))
  finally:
    cap.release()

  y0, y1 = _activeSpan(rowMax)
  x0, x1 = _activeSpan(colMax)
  if (x0, y0, x1, y1) == (0, 0, info.width, info.height):
    return None
  if (x1 - x0) < info.width * LETTERBOX_MIN_ACTIVE or (y1 - y0) < info.height * LETTERBOX_MIN_ACTIVE:
    _warn("黒帯の検出結果が不自然なため無視します")
    return None
  sx = size[0] / info.width
  sy = size[1] / info.height
  return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)


def _sourceStep(info: VideoInfo, outFps: float, fitCount: int, fitMode: str) -> float:
  """出力 1 フレームあたりに進むソースフレーム数。stretch では映像全体を fitCount フレームへ伸縮する。"""
  if fitMode == "stretch":
    return info.frameCount / max(1, fitCount)
  return info.fps / outFps


def _thumbnail(frame: np.ndarray) -> np.ndarray:
  """カット判定用の縮小グレー画像 (0..1)。"""
  gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
  return cv2.resize(gray, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


class VideoSource:
  """出力フレーム番号に対応するソース映像を合成して返す。"""

  def __init__(self, info: VideoInfo, size: tuple[int, int], outFps: float, fitCount: int, cfg):
    self.info = info
    self.size = size
    self.fitMode = cfg.fitMode
    self.blend = cfg.stretchBlend and cfg.fitMode == "stretch"
    self.cutThreshold = cfg.cutThreshold
    self.step = _sourceStep(info, outFps, fitCount, cfg.fitMode)
    self.cap = _openCapture(info.path)
    self._outIndex = 0
    self._frames = {}         # ソースフレーム番号 -> BGR 画像（直近 2 枚だけ保持）
    self._lastRead = -1       # 最後に読んだソースフレーム番号
    self._lastThumb = None
    self._cuts = set()        # 直前のフレームとの間にカットがあるソースフレーム番号
    self._lastShown = None    # 前回の出力で主に使ったソースフレーム番号
    self._exhausted = False

  # -- ソース位置の計算 --------------------------------------------------
  def _sourcePosition(self, outIndex: int) -> float | None:
    """出力フレーム番号に対応するソース位置（フレーム単位の実数）。範囲外なら None。"""
    pos = outIndex * self.step
    last = self.info.frameCount - 1
    if self.fitMode == "stretch":
      return min(pos, float(last))
    if self.fitMode == "loop":
      return math.fmod(pos, float(self.info.frameCount))
    return pos if pos < self.info.frameCount else None

  # -- 読み込み ----------------------------------------------------------
  def _rewind(self) -> None:
    """先頭へ戻る（ループ時）。シークできなければ開き直す。"""
    if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
      self.cap.release()
      self.cap = _openCapture(self.info.path)
    self._frames.clear()
    self._cuts.clear()
    self._lastRead = -1
    self._lastThumb = None
    self._exhausted = False

  def _markExhausted(self) -> None:
    """想定より早く読み切ったときに、実際のフレーム数へ合わせる。"""
    self._exhausted = True
    actual = self._lastRead + 1
    if actual <= 0:
      raise VideoError(f"動画からフレームを 1 枚も読めません: {self.info.path}")
    if actual < self.info.frameCount:
      _warn(f"動画の実フレーム数 ({actual}) がメタデータ ({self.info.frameCount}) より少ないため補正します")
      self.info.frameCount = actual

  def _store(self, index: int, frame: np.ndarray) -> None:
    """読んだフレームを出力解像度にそろえて保持し、カットを判定する。"""
    if (frame.shape[1], frame.shape[0]) != self.size:
      frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
    if self.cutThreshold > 0.0:
      thumb = _thumbnail(frame)
      if self._lastThumb is not None and float(np.abs(thumb - self._lastThumb).mean()) > self.cutThreshold:
        self._cuts.add(index)
      self._lastThumb = thumb
    self._frames[index] = frame
    for old in [k for k in self._frames if k < index - 1]:
      del self._frames[old]

  def _readNext(self) -> None:
    """次のソースフレームを 1 枚読む。"""
    ok, frame = self.cap.read()
    if not ok or frame is None:
      self._markExhausted()
      return
    self._lastRead += 1
    self._store(self._lastRead, frame)

  def _ensureLoaded(self, index: int) -> None:
    """ソースフレーム index と index+1 を読み込み済みにする。"""
    if index < self._lastRead - 1:
      self._rewind()
    last = min(index + 1, self.info.frameCount - 1)
    while self._lastRead < last and not self._exhausted:
      self._readNext()

  # -- 合成 --------------------------------------------------------------
  def _compose(self, index: int, frac: float) -> tuple[np.ndarray | None, int | None]:
    """ソース位置 index + frac のフレームを作り、(画像, 主に使ったフレーム番号) を返す。"""
    f0 = self._frames.get(index)
    if f0 is None:
      # 末尾を読み切れなかった場合は、手元にある最新のフレームで代用する
      if not self._frames:
        return None, None
      latest = max(self._frames)
      return self._frames[latest], latest
    f1 = self._frames.get(index + 1)
    if f1 is None or frac < BLEND_EPS:
      return f0, index
    shown = index if frac < NEAREST_SWITCH else index + 1
    # カットをまたぐ 2 枚は混ぜない（二重写しになるため）
    if self.blend and (index + 1) not in self._cuts:
      return cv2.addWeighted(f0, 1.0 - frac, f1, frac, 0.0), shown
    return (f0 if shown == index else f1), shown

  def _crossedCut(self, shown: int) -> bool:
    """前回の出力から今回までの間にカット（またはループの繋ぎ目）を越えたか。"""
    last = self._lastShown
    if last is None:
      return False
    if shown < last:
      return True
    crossed = any(last < c <= shown for c in self._cuts)
    self._cuts = {c for c in self._cuts if c > shown}
    return crossed

  # -- 公開 API ----------------------------------------------------------
  def read(self) -> tuple[np.ndarray | None, bool]:
    """次の出力フレーム (BGR) と、追跡をリセットすべきかどうかを返す。終端なら (None, False)。"""
    pos = self._sourcePosition(self._outIndex)
    if pos is None:
      return None, False
    index = int(math.floor(pos))
    frac = pos - index
    self._ensureLoaded(index)
    frame, shown = self._compose(index, frac)
    if frame is None:
      return None, False
    cut = self._crossedCut(shown)
    self._lastShown = shown
    self._outIndex += 1
    return frame, cut

  def release(self) -> None:
    """動画ファイルを閉じる。"""
    self.cap.release()
