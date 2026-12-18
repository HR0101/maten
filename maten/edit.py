"""音楽の小節構造とショット境界から、出力フレーム単位の編集プランを組み立てる。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

HEAD_MARGIN_FRAMES = 2


@dataclass(frozen=True)
class Segment:
  startFrame: int
  endFrame: int
  sourceStart: int
  sourceEnd: int
  shotIndex: int = 0
  energy: float = 0.5
  isDrop: bool = False

  @property
  def frameCount(self) -> int:
    return max(0, self.endFrame - self.startFrame)


def _shotMargin(shotLen: int) -> int:
  return min(HEAD_MARGIN_FRAMES, max(0, (shotLen - 1) // 2))


def _usable(shot: tuple[int, int]) -> float:
  shotLen = max(1, int(shot[1]) - int(shot[0]))
  margin = _shotMargin(shotLen)
  return max(1.0, float(shotLen - 2 * margin))


def _pickShot(
  shots: Sequence[tuple[int, int]],
  neededFrames: int,
  cursor: int,
) -> tuple[int, tuple[int, int], int]:
  if not shots:
    raise ValueError("shots は空にできません")

  weights = [_usable(s) for s in shots]
  totalWeight = sum(weights)

  if totalWeight <= 0.0:
    idx = cursor % len(shots)
  else:
    bestIdx = cursor % len(shots)
    bestScore = -1.0
    for offset in range(len(shots)):
      i = (cursor + offset) % len(shots)
      usable = weights[i]
      fitRatio = min(1.0, usable / float(max(1, neededFrames)))
      score = fitRatio + (usable / totalWeight) * 0.1
      if score > bestScore:
        bestScore = score
        bestIdx = i
    idx = bestIdx

  shot = shots[idx]
  shotStart = int(shot[0])
  shotEnd = max(shotStart + 1, int(shot[1]))
  shotLen = shotEnd - shotStart
  margin = _shotMargin(shotLen)
  sourceStart = max(shotStart, min(shotEnd - 1, shotStart + margin))
  return idx, (shotStart, shotEnd), sourceStart


def _extractBars(structure: Any, fps: float, frameCount: int) -> list[tuple[float, float, float, bool]]:
  rawBars = getattr(structure, "bars", None)
  barIntensity = getattr(structure, "barIntensity", None)
  rawDrops = getattr(structure, "drops", None)
  drops = {float(x) for x in rawDrops} if rawDrops is not None and len(rawDrops) > 0 else set()

  bars: list[tuple[float, float, float, bool]] = []
  if rawBars is not None and len(rawBars) > 0:
    barList = [float(x) for x in rawBars]
    for i, startSec in enumerate(barList):
      if not math.isfinite(startSec):
        continue
      if i + 1 < len(barList) and math.isfinite(barList[i + 1]) and barList[i + 1] > startSec:
        endSec = barList[i + 1]
      else:
        step = (barList[1] - barList[0]) if len(barList) > 1 else max(1.0, float(frameCount) / fps)
        endSec = startSec + max(1.0 / fps, step)
      energy = 0.5
      if barIntensity is not None and i < len(barIntensity):
        val = float(barIntensity[i])
        if math.isfinite(val):
          energy = val
      isDrop = any(abs(startSec - d) < 1e-3 for d in drops)
      bars.append((startSec, endSec, energy, isDrop))

  if not bars:
    totalSec = max(1.0 / fps, float(max(1, frameCount)) / fps)
    bars.append((0.0, totalSec, 0.5, False))
  return bars


def buildEditPlan(
  structure: Any,
  shots: Sequence[tuple[int, int]],
  fps: float,
  frameCount: int,
) -> list[Segment]:
  if not shots:
    raise ValueError("shots は空にできません")
  if not math.isfinite(fps) or fps <= 0.0:
    raise ValueError(f"fps は正の有限値である必要があります: {fps}")

  targetFrames = max(1, int(frameCount))
  normalizedShots = [(int(s), max(int(s) + 1, int(e))) for s, e in shots]
  bars = _extractBars(structure, fps, targetFrames)

  plan: list[Segment] = []
  outCursor = 0
  shotCursor = 0

  for startSec, endSec, energy, isDrop in bars:
    remaining = targetFrames - outCursor
    if remaining <= 0:
      break
    segFrames = max(1, min(remaining, int(round((endSec - startSec) * fps))))
    shotIdx, (shotStart, shotEnd), sourceStart = _pickShot(normalizedShots, segFrames, shotCursor)
    sourceEnd = max(sourceStart + 1, min(shotEnd, sourceStart + segFrames))

    plan.append(
      Segment(
        startFrame=outCursor,
        endFrame=outCursor + segFrames,
        sourceStart=sourceStart,
        sourceEnd=sourceEnd,
        shotIndex=shotIdx,
        energy=energy,
        isDrop=isDrop,
      )
    )
    outCursor += segFrames
    shotCursor = (shotIdx + 1) % len(normalizedShots)

  if outCursor < targetFrames:
    remaining = targetFrames - outCursor
    shotIdx, (shotStart, shotEnd), sourceStart = _pickShot(normalizedShots, remaining, shotCursor)
    sourceEnd = max(sourceStart + 1, min(shotEnd, sourceStart + remaining))
    plan.append(
      Segment(
        startFrame=outCursor,
        endFrame=targetFrames,
        sourceStart=sourceStart,
        sourceEnd=sourceEnd,
        shotIndex=shotIdx,
        energy=0.5,
        isDrop=False,
      )
    )

  return plan


def describePlan(plan: Sequence[Segment], fps: float = 30.0) -> str:
  if not plan:
    return "EditPlan(0 segments, 0.00s)"
  totalFrames = sum(seg.frameCount for seg in plan)
  uniqueShots = len({seg.shotIndex for seg in plan})
  dur = float(totalFrames) / fps if (math.isfinite(fps) and fps > 0.0) else 0.0
  return f"EditPlan({len(plan)} segments, {totalFrames} frames / {dur:.2f}s, {uniqueShots} shots)"
