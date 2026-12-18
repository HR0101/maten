"""曲の骨格（小節・フレーズ・盛り上がり）を取り出し、映像の編集と演出の強さに使う。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BEATS_PER_BAR = 4          # 4 拍子として扱う
INTENSITY_SMOOTH_BARS = 2  # 盛り上がりを均す小節数
INTENSITY_LOW = 5.0        # 正規化の下側パーセンタイル
INTENSITY_HIGH = 95.0      # 正規化の上側パーセンタイル
DROP_RISE = 0.22           # ひとつ前の区間からこれ以上上がったら「段差」とみなす
DROP_SPAN_BARS = 4         # 段差の判定に使う、ひとつ前の区間の長さ（小節）
ACCENT_DECAY = 0.9         # 段差での演出の強まりが収まるまでの時定数 (秒)
FLASH_DECAY = 0.12         # 段差での閃光が収まるまでの時定数 (秒)
MIN_BARS = 2


@dataclass
class Structure:
  beats: np.ndarray         # 拍の時刻 (秒)
  bars: np.ndarray          # 小節頭の時刻 (秒)
  barIntensity: np.ndarray  # 小節ごとの盛り上がり 0..1
  drops: np.ndarray         # 盛り上がりが大きく上がる小節頭の時刻 (秒)

  def intensityAt(self, t: float) -> float:
    """時刻 t の盛り上がりを返す（小節の間は線形に補間する）。"""
    if self.bars.size == 0 or self.barIntensity.size == 0:
      return 1.0
    if self.bars.size == 1:
      return float(self.barIntensity[0])
    return float(np.interp(t, self.bars, self.barIntensity,
                           left=self.barIntensity[0], right=self.barIntensity[-1]))

  def accentAt(self, t: float) -> float:
    """直前の段差からの経過で決まる、演出を強める量 0..1。"""
    return _decayFrom(self.drops, t, ACCENT_DECAY)

  def flashAt(self, t: float) -> float:
    """段差の瞬間だけ立ち上がる閃光の量 0..1。"""
    return _decayFrom(self.drops, t, FLASH_DECAY)

  def barIndexAt(self, t: float) -> int:
    """時刻 t が何小節目かを返す。"""
    if self.bars.size == 0:
      return 0
    return int(np.clip(np.searchsorted(self.bars, t, side="right") - 1, 0, self.bars.size - 1))


def _decayFrom(times: np.ndarray, t: float, tau: float) -> float:
  """直前の時刻からの経過に応じて 1 から減衰する値を返す。"""
  if times.size == 0 or tau <= 0.0:
    return 0.0
  index = int(np.searchsorted(times, t, side="right") - 1)
  if index < 0:
    return 0.0
  return float(np.exp(-max(0.0, t - times[index]) / tau))


def _downbeatPhase(beats: np.ndarray, ana) -> int:
  """4 拍のうちどれが小節頭かを、低域の強さの合計が最大になる位相で決める。"""
  if beats.size < BEATS_PER_BAR or ana.times.size == 0:
    return 0
  low = ana.sample("low", beats + 1e-3)
  scores = [float(low[phase::BEATS_PER_BAR].sum()) for phase in range(BEATS_PER_BAR)]
  return int(np.argmax(scores))


def _barIntensity(bars: np.ndarray, ana) -> np.ndarray:
  """小節ごとに、低域・全帯域・オンセットを合わせた盛り上がりを 0..1 で返す。"""
  if bars.size == 0:
    return np.zeros(0, np.float32)
  if ana.times.size == 0:
    return np.ones(bars.size, np.float32)
  values = np.empty(bars.size, np.float32)
  for i, start in enumerate(bars):
    end = bars[i + 1] if i + 1 < bars.size else start + (bars[1] - bars[0] if bars.size > 1 else 1.0)
    mask = (ana.times >= start) & (ana.times < end)
    if not mask.any():
      values[i] = float(ana.sample("low", start))
      continue
    low = float(ana.bands["low"][mask].mean())
    mid = float(ana.bands["mid"][mask].mean())
    onset = float(ana.onset[mask].mean())
    val = 0.5 * low + 0.3 * mid + 0.2 * onset
    values[i] = val if np.isfinite(val) else 0.0

  if bars.size >= INTENSITY_SMOOTH_BARS:
    k = np.ones(INTENSITY_SMOOTH_BARS, dtype=np.float32) / float(INTENSITY_SMOOTH_BARS)
    values = np.convolve(values, k, mode="same")

  lo = float(np.percentile(values, INTENSITY_LOW))
  hi = float(np.percentile(values, INTENSITY_HIGH))
  if not np.isfinite(lo) or not np.isfinite(hi) or (hi - lo) < 1e-6:
    return np.full(bars.size, 0.5, dtype=np.float32)
  return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _detectDrops(bars: np.ndarray, barIntensity: np.ndarray) -> np.ndarray:
  """直前の区間から大きく盛り上がった小節頭を段差（ドロップ）として拾う。"""
  if bars.size < DROP_SPAN_BARS + 1:
    return np.zeros(0, dtype=np.float64)
  drops = []
  for i in range(DROP_SPAN_BARS, bars.size):
    prevMean = float(barIntensity[i - DROP_SPAN_BARS:i].mean())
    if float(barIntensity[i]) - prevMean >= DROP_RISE:
      drops.append(float(bars[i]))
  return np.asarray(drops, dtype=np.float64)


def analyzeStructure(ana) -> Structure:
  """Analysis から小節・盛り上がり・段差の Structure を作る。"""
  beats = np.asarray(ana.beats, dtype=np.float64)
  if beats.size == 0:
    return Structure(
      beats=beats,
      bars=np.array([0.0], dtype=np.float64),
      barIntensity=np.array([1.0], dtype=np.float32),
      drops=np.zeros(0, dtype=np.float64),
    )
  phase = _downbeatPhase(beats, ana)
  bars = beats[phase::BEATS_PER_BAR]
  if bars.size == 0:
    bars = beats[:1]
  barIntensity = _barIntensity(bars, ana)
  drops = _detectDrops(bars, barIntensity)
  return Structure(beats=beats, bars=bars, barIntensity=barIntensity, drops=drops)
