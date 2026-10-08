"""曲の小節に合わせて素材のカットを並べ替え、MV のような編集表を作る。

素材をそのまま等速・等倍で流すと、曲の展開と映像の切り替わりが噛み合わない。
ここでは素材をカット（ショット）単位に分け、盛り上がりに応じた長さのフレーズごとに
別のショットを割り当てる。切り替えは必ず小節頭に置くので、拍で映像が切り替わる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_SEGMENT_SEC = 0.9      # これより短い区間は作らない
SPEED_MIN = 0.3            # 素材の再生速度の下限（出力 1 フレームあたりのソースフレーム数）
SPEED_SLOW = 0.55          # 静かな場面の速度
SPEED_FAST = 0.95          # 盛り上がりでの速度
AVOID_RECENT_SHOTS = 4     # 直前に使ったショットは避ける本数
MIRROR_CHANCE = 0.3        # 左右反転して使う割合（同じショットでも見え方が変わる）
HEAD_MARGIN_FRAMES = 2     # ショットの端は切り替わりが混ざるので少し内側から使う
RNG_SEED = 20260920

# 盛り上がり（0..1）ごとの、1 カットの長さ（小節数）
CUT_BARS = ((0.35, 4), (0.70, 2), (1.01, 2))


@dataclass
class Segment:
  startFrame: int     # 出力フレーム（この区間の先頭）
  endFrame: int       # 出力フレーム（この区間の終わり、含まない）
  shot: int           # 使うショット番号
  sourceStart: float  # ショット内の開始位置（ソースフレーム）
  speed: float        # 出力 1 フレームあたりに進むソースフレーム数
  mirror: bool = False  # 左右反転して使うか

  @property
  def length(self) -> int:
    return self.endFrame - self.startFrame


def _cutBars(intensity: float) -> int:
  """盛り上がりから、1 カットの長さ（小節数）を決める。"""
  for threshold, bars in CUT_BARS:
    if intensity < threshold:
      return bars
  return CUT_BARS[-1][1]


def _cutFrames(structure, fps: float, frameCount: int) -> list[int]:
  """カットを置く出力フレーム番号を、小節頭の上に並べる。"""
  minLength = max(1, int(MIN_SEGMENT_SEC * fps))
  bars = structure.bars
  drops = set(np.round(np.asarray(structure.drops) * fps).astype(int).tolist())
  frames = [0]
  index = 0
  while index < bars.size:
    frame = int(round(bars[index] * fps))
    if frame >= frameCount:
      break
    if frame - frames[-1] >= minLength:
      frames.append(frame)
    step = _cutBars(float(structure.barIntensity[index]))
    # 盛り上がりが急に上がる小節（サビ頭など）では必ず切る
    nextIndex = index + step
    for look in range(index + 1, min(nextIndex, bars.size)):
      if int(round(bars[look] * fps)) in drops:
        nextIndex = look
        break
    index = max(index + 1, nextIndex)
  return frames


def _speedFor(intensity: float) -> float:
  """盛り上がりに応じた素材の再生速度。静かな場面ほどゆっくり流す。"""
  return SPEED_SLOW + (SPEED_FAST - SPEED_SLOW) * float(np.clip(intensity, 0.0, 1.0))


def _pickShot(shots, needed: float, recent: list, rng) -> tuple[int, float, float]:
  """必要なフレーム数を賄えるショットを選び、(ショット番号, 開始位置, 速度倍率) を返す。"""
  order = list(range(len(shots)))
  rng.shuffle(order)
  # 直前に使っていない、長さが足りるショットを優先する
  candidates = [i for i in order if i not in recent and _usable(shots[i]) >= needed]
  if not candidates:
    candidates = [i for i in order if _usable(shots[i]) >= needed]
  if not candidates:
    candidates = [max(order, key=lambda i: _usable(shots[i]))]

  index = candidates[0]
  start, end = shots[index]
  usable = _usable(shots[index])
  scale = 1.0 if usable >= needed else max(SPEED_MIN / max(needed, 1e-6), usable / max(needed, 1e-6))
  span = min(needed * scale, usable)
  offset = float(rng.uniform(0.0, max(0.0, usable - span)))
  return index, start + HEAD_MARGIN_FRAMES + offset, scale


def _usable(shot: tuple) -> float:
  """ショットのうち、端の混ざりを除いて使える長さ（フレーム）。"""
  return max(0.0, (shot[1] - shot[0]) - 2 * HEAD_MARGIN_FRAMES)


def buildEditPlan(structure, shots: list, fps: float, frameCount: int) -> list[Segment]:
  """小節に合わせた区間ごとに、使うショットと再生速度を決めた編集表を作る。"""
  if not shots:
    raise ValueError("ショットが 1 つもありません")
  rng = np.random.default_rng(RNG_SEED)
  cuts = _cutFrames(structure, fps, frameCount) + [frameCount]
  plan = []
  recent: list[int] = []
  for start, end in zip(cuts[:-1], cuts[1:]):
    if end <= start:
      continue
    intensity = structure.intensityAt(start / fps)
    speed = _speedFor(intensity)
    needed = (end - start) * speed
    shot, sourceStart, scale = _pickShot(shots, needed, recent, rng)
    plan.append(Segment(startFrame=start, endFrame=end, shot=shot,
                        sourceStart=sourceStart, speed=speed * scale,
                        mirror=bool(rng.random() < MIRROR_CHANCE)))
    recent.append(shot)
    if len(recent) > AVOID_RECENT_SHOTS:
      recent.pop(0)
  return plan


def describePlan(plan: list, fps: float) -> str:
  """編集表の概要を 1 行にまとめる。"""
  if not plan:
    return "カットなし"
  lengths = np.array([seg.length for seg in plan], np.float32) / fps
  speeds = np.array([seg.speed for seg in plan], np.float32)
  mirrored = sum(1 for seg in plan if seg.mirror)
  return (f"{len(plan)} カット  1 カット {lengths.min():.1f}〜{lengths.max():.1f}s"
          f"（中央値 {np.median(lengths):.1f}s）  速度 {speeds.min():.2f}〜{speeds.max():.2f}x"
          f"  左右反転 {mirrored} カット")
