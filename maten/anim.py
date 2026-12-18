"""ビートと帯域エネルギーから各辺の伸長量を決め、ビルの面の押し出しと光の線を描画インスタンスにする。

面の押し出しは、辺に接するビルの面を帯として切り出し、辺の延長方向へ伸ばしたもの。
伸びた部分には、辺の端の断面（帯の幅ぶんの画素）を延長方向へ線状に引き伸ばした模様が貼られる。
stretchDepth を大きくすると、断面ではなく奥行きのある外壁を引き伸ばすようになる。
"""

from __future__ import annotations

import cv2
import numpy as np

STRIDE = 10
FACE_STRIDE = 11

MIN_SEGMENT_PX = 1e-3
MIN_EXT_PX = 1.5
MIN_EXT_RATIO = 0.15
EXT_RAMP = 2.5
JITTER_HASH = 7.3
FACE_ALPHA_GAIN = 3.0
FACE_EDGE_MARGIN = 1.0
FALLBACK_FACE_RATIO = 0.3
OCCUPANCY_SCALE = 8
GLOW_ALPHA_GAIN = 0.9
GLOW_FADE = 0.85
EDGE_WIDTH_RATIO = 0.8
EDGE_ALPHA_FLOOR = 0.3
EDGE_FADE = 0.0
ATTACK_EPS = 1e-4
DECAY_EPS = 1e-3
MIN_BEAT_SPAN = 1e-3
HOLD_DROP = 0.25
HUE_DEGREES = 360.0


def beatEnvelope(t, beats: np.ndarray, cfg) -> np.ndarray:
  """直近のビートからの経過時間に応じた 0..1 のエンベロープを返す（NaN/重複/ゼロ除算保護）。"""
  tArr = np.atleast_1d(np.asarray(t, np.float64))
  bRaw = np.asarray(beats, np.float64).ravel()
  bClean = np.unique(bRaw[np.isfinite(bRaw)])
  if bClean.size == 0 or tArr.size == 0:
    return np.zeros_like(tArr, dtype=np.float32)

  tSafe = np.where(np.isfinite(tArr), tArr, -1.0)
  idx = np.searchsorted(bClean, tSafe, side="right") - 1
  valid = (idx >= 0) & np.isfinite(tArr)
  idx = np.clip(idx, 0, bClean.size - 1)
  dt = np.maximum(tSafe - bClean[idx], 0.0)
  nxt = np.clip(idx + 1, 0, bClean.size - 1)
  span = np.maximum(bClean[nxt] - bClean[idx], MIN_BEAT_SPAN)

  if cfg.envShape == "saw":
    env = np.clip(dt / span, 0.0, 1.0)
  elif cfg.envShape == "hold":
    env = np.clip(1.0 - HOLD_DROP * (dt / span), 0.0, 1.0)
  else:  # spike
    attack = max(float(cfg.attack), ATTACK_EPS)
    decay = max(float(cfg.decay), DECAY_EPS)
    env = np.where(
      dt < attack,
      np.clip(dt / attack, 0.0, 1.0),
      np.exp(-(dt - attack) / decay),
    )

  env = np.where(valid, env, 0.0)
  env = np.power(np.clip(np.nan_to_num(env, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0), float(cfg.curve))
  return np.nan_to_num(env, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def packInstances(p0, p1, width, color, alpha, fade) -> np.ndarray:
  n = p0.shape[0]
  if n == 0:
    return np.zeros((0, STRIDE), np.float32)
  out = np.empty((n, STRIDE), np.float32)
  out[:, 0:2] = p0
  out[:, 2:4] = p1
  out[:, 4] = width
  out[:, 5:8] = color
  out[:, 8] = alpha
  out[:, 9] = fade
  return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def packFaces(anchor, tip, band0, band1, depth, alpha, color) -> np.ndarray:
  n = anchor.shape[0]
  if n == 0:
    return np.zeros((0, FACE_STRIDE), np.float32)
  out = np.empty((n, FACE_STRIDE), np.float32)
  out[:, 0:2] = anchor
  out[:, 2:4] = tip
  out[:, 4] = band0
  out[:, 5] = band1
  out[:, 6] = depth
  out[:, 7] = alpha
  out[:, 8:11] = color
  return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _palette(seeds: np.ndarray, cfg) -> np.ndarray:
  if seeds.size == 0:
    return np.zeros((0, 3), np.float32)
  hues = np.mod(cfg.hue + (seeds - 0.5) * cfg.hueSpread, 1.0)
  hsv = np.stack([
    hues * HUE_DEGREES,
    np.full_like(hues, cfg.saturation),
    np.ones_like(hues),
  ], axis=1).astype(np.float32)
  return cv2.cvtColor(hsv.reshape(-1, 1, 3), cv2.COLOR_HSV2RGB).reshape(-1, 3)


def _sampleFrameColor(rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
  if pts.shape[0] == 0:
    return np.zeros((0, 3), np.float32)
  h, w = rgb.shape[:2]
  ptsClean = np.nan_to_num(pts, nan=0.0)
  x = np.clip(ptsClean[:, 0].astype(np.int32), 0, w - 1)
  y = np.clip(ptsClean[:, 1].astype(np.int32), 0, h - 1)
  c = rgb[y, x].astype(np.float32) / 255.0
  mx = c.max(axis=1, keepdims=True) + 1e-5
  return np.clip(c / mx, 0.0, 1.0)


def _density(cfg, intensity: float) -> float:
  low = 1.0 - cfg.dynamicRange
  return float(np.clip(cfg.topRatio * (low + cfg.dynamicRange * intensity), 0.0, 1.0))


def _trackArrays(tracks, cfg, height: int, intensity: float) -> dict:
  arr = {
    "p0": np.array([tr.p0 for tr in tracks], np.float32).reshape(-1, 2),
    "p1": np.array([tr.p1 for tr in tracks], np.float32).reshape(-1, 2),
    "seeds": np.nan_to_num(np.array([tr.seed for tr in tracks], np.float32), nan=0.5),
    "score": np.nan_to_num(np.array([tr.score for tr in tracks], np.float32), nan=0.0),
    "faceSide": np.nan_to_num(np.array([tr.faceSide for tr in tracks], np.float32), nan=1.0),
    "faceWidth": np.nan_to_num(np.array([tr.faceWidth for tr in tracks], np.float32), nan=0.0),
    "openStart": np.nan_to_num(np.array([tr.openStart for tr in tracks], np.float32), nan=0.0),
    "openEnd": np.nan_to_num(np.array([tr.openEnd for tr in tracks], np.float32), nan=0.0),
    "detailStart": np.nan_to_num(np.array([tr.detailStart for tr in tracks], np.float32), nan=0.0),
    "detailEnd": np.nan_to_num(np.array([tr.detailEnd for tr in tracks], np.float32), nan=0.0),
  }
  finiteMask = np.isfinite(arr["p0"]).all(axis=1) & np.isfinite(arr["p1"]).all(axis=1)
  arr["length"] = np.where(finiteMask, np.linalg.norm(arr["p1"] - arr["p0"], axis=1), 0.0)
  raw = np.where(arr["faceWidth"] > 0.0, arr["faceWidth"], arr["length"] * FALLBACK_FACE_RATIO)
  raw = np.maximum(raw, arr["length"] * cfg.bandLengthRatio)
  arr["bandWidth"] = np.clip(raw, cfg.faceMinWidth, max(cfg.faceMinWidth, cfg.faceMaxHeightRel * height))
  big = finiteMask & (arr["length"] >= max(MIN_SEGMENT_PX, cfg.minEdgeRel * height))
  big &= (arr["bandWidth"] >= cfg.minFaceRel * height)
  keep = np.flatnonzero(big)
  order = keep[np.argsort(arr["length"][keep], kind="stable")]
  used = max(1, int(np.ceil(order.size * _density(cfg, intensity)))) if order.size else 0
  order = order[order.size - used:]
  return {k: v[order] for k, v in arr.items()}


def _amplitude(t: float, seeds, score, ana, cfg) -> np.ndarray:
  if seeds.size == 0:
    return np.zeros((0,), np.float32)
  beats = getattr(ana, "beats", np.zeros((0,), np.float64)) if ana is not None else np.zeros((0,), np.float64)
  env = beatEnvelope(t - seeds * cfg.stagger - cfg.beatOffset, beats, cfg)
  band = float(ana.sample(cfg.energyBand, t)) if ana is not None else 1.0
  if not np.isfinite(band):
    band = 0.0
  return np.nan_to_num(env * (cfg.energyFloor + (1.0 - cfg.energyFloor) * band) * score, nan=0.0)


def _extension(amp, seeds, bandWidth, cfg, height: int) -> np.ndarray:
  jitter = 1.0 - cfg.extJitter * np.mod(seeds * JITTER_HASH, 1.0)
  full = np.minimum(bandWidth * cfg.extAspect, cfg.maxExtRel * height)
  return full * np.clip(amp * EXT_RAMP, 0.0, 1.0) * jitter


def _directions(arr, unit, mode: str, size: tuple) -> list:
  p0, p1 = arr["p0"], arr["p1"]
  openStart, openEnd = arr["openStart"], arr["openEnd"]
  detailStart, detailEnd = arr["detailStart"], arr["detailEnd"]
  width, height = size
  if mode in ("up", "out"):
    if mode == "up":
      sign = np.where(unit[:, 1] <= 0.0, 1.0, -1.0).astype(np.float32)
    else:
      center = np.array([width * 0.5, height * 0.5], np.float32)
      mid = (p0 + p1) * 0.5
      sign = np.where(np.sum(unit * (mid - center), axis=1) >= 0.0, 1.0, -1.0).astype(np.float32)
    forward = sign > 0
    return [(sign, np.where(forward[:, None], p1, p0),
             np.where(forward, openEnd, openStart), np.where(forward, detailEnd, detailStart))]
  one = np.ones(p0.shape[0], np.float32)
  if mode == "both":
    return [(one, p1, openEnd, detailEnd), (-one, p0, openStart, detailStart)]
  return [(one, p1, openEnd, detailEnd)]


def _colors(p0, p1, seeds, cfg, rgb) -> np.ndarray:
  if cfg.colorMode == "frame" and rgb is not None:
    return _sampleFrameColor(rgb, (p0 + p1) * 0.5)
  return _palette(seeds, cfg)


def _faceBands(sign, faceSide, bandWidth) -> tuple[np.ndarray, np.ndarray]:
  side = np.where(faceSide >= 0.0, 1.0, -1.0)
  near = sign * side * -FACE_EDGE_MARGIN
  far = sign * side * bandWidth
  return np.minimum(near, far), np.maximum(near, far)


def _bandCorners(anchor, unit, sign, ext, band0, band1) -> np.ndarray:
  direction = unit * sign[:, None]
  normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
  tip = anchor + direction * ext[:, None]
  return np.stack([
    anchor + normal * band0[:, None],
    anchor + normal * band1[:, None],
    tip + normal * band1[:, None],
    tip + normal * band0[:, None],
  ], axis=1)


def _tryPlace(occupancy: np.ndarray, poly: np.ndarray, maxOverlap: float) -> bool:
  if poly.size == 0 or not np.isfinite(poly).all():
    return False
  height, width = occupancy.shape
  x0 = max(0, int(np.floor(poly[:, 0].min())))
  y0 = max(0, int(np.floor(poly[:, 1].min())))
  x1 = min(width, int(np.ceil(poly[:, 0].max())) + 1)
  y1 = min(height, int(np.ceil(poly[:, 1].max())) + 1)
  if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
    return False

  local = np.zeros((y1 - y0, x1 - x0), np.uint8)
  cv2.fillConvexPoly(local, np.round(poly - [x0, y0]).astype(np.int32), 1)
  area = int(local.sum())
  if area == 0:
    return False
  region = occupancy[y0:y1, x0:x1]
  if int(np.count_nonzero(region & local)) > maxOverlap * area:
    return False
  region |= local
  return True


def _selectNonOverlapping(footprints: list, allowed: np.ndarray, size: tuple, cfg) -> np.ndarray:
  count = footprints[0].shape[0]
  keep = np.zeros((len(footprints), count), bool)
  occupancy = np.zeros((max(1, size[1] // OCCUPANCY_SCALE), max(1, size[0] // OCCUPANCY_SCALE)), np.uint8)
  for i in range(count - 1, -1, -1):
    for d, corners in enumerate(footprints):
      if allowed[d, i]:
        keep[d, i] = _tryPlace(occupancy, corners[i] / OCCUPANCY_SCALE, cfg.maxOverlap)
  return keep


def _faceInstances(arr, unit, ext, maxExt, amp, color, directions, cfg, size) -> list:
  live = (ext > MIN_EXT_PX) & (ext >= MIN_EXT_RATIO * arr["bandWidth"])
  if not live.any():
    return []
  bands = [_faceBands(sign, arr["faceSide"], arr["bandWidth"]) for sign, _, _, _ in directions]
  allowed = np.stack([(openness >= cfg.minEndOpen) & (detail >= cfg.minSourceDetail)
                      for _, _, openness, detail in directions])
  if cfg.avoidOverlap:
    footprints = [_bandCorners(anchor, unit, sign, maxExt, band0, band1)
                  for (sign, anchor, _, _), (band0, band1) in zip(directions, bands)]
    keep = _selectNonOverlapping(footprints, allowed, size, cfg)
  else:
    keep = allowed

  depth = np.minimum(np.full_like(ext, cfg.stretchDepth), arr["length"])
  alpha = np.clip(amp * FACE_ALPHA_GAIN, 0.0, 1.0)
  parts = []
  for d, ((sign, anchor, _, _), (band0, band1)) in enumerate(zip(directions, bands)):
    sel = live & keep[d]
    if not sel.any():
      continue
    tip = anchor + unit * (sign * ext)[:, None]
    parts.append(packFaces(
      anchor[sel], tip[sel], band0[sel], band1[sel], depth[sel], alpha[sel], color[sel],
    ))
  return parts


def _lineInstances(arr, unit, ext, amp, color, directions, cfg) -> list:
  lines = []
  live = ext > MIN_EXT_PX
  if cfg.lineAlpha > 0.0 and live.any():
    for sign, anchor, _, _ in directions:
      tip = anchor + unit * (sign * ext)[:, None]
      lines.append(packInstances(
        anchor[live], tip[live], cfg.lineWidth, color[live],
        np.clip(amp[live], 0.0, 1.0) * GLOW_ALPHA_GAIN * cfg.lineAlpha, GLOW_FADE,
      ))
  if cfg.baseAlpha > 0.0:
    edgeAlpha = np.clip(cfg.baseAlpha * (EDGE_ALPHA_FLOOR + (1.0 - EDGE_ALPHA_FLOOR) * amp), 0.0, 1.0)
    lines.append(packInstances(
      arr["p0"], arr["p1"], cfg.lineWidth * EDGE_WIDTH_RATIO, color, edgeAlpha, EDGE_FADE))
  return lines


def _concat(parts: list, limit: int, stride: int) -> np.ndarray:
  if not parts:
    return np.zeros((0, stride), np.float32)
  return np.concatenate(parts, axis=0)[:limit]


def buildInstances(tracks, t: float, ana, cfg, size: tuple, rgb=None,
                   intensity: float = 1.0, accent: float = 0.0) -> tuple:
  emptyFaces = np.zeros((0, FACE_STRIDE), np.float32)
  emptyLines = np.zeros((0, STRIDE), np.float32)
  if not tracks:
    return emptyFaces, emptyLines
  arr = _trackArrays(tracks, cfg, size[1], intensity)
  if arr["p0"].shape[0] == 0:
    return emptyFaces, emptyLines

  p0, p1, length = arr["p0"], arr["p1"], arr["length"]
  unit = (p1 - p0) / np.maximum(length[:, None], MIN_SEGMENT_PX)
  amp = _amplitude(t, arr["seeds"], arr["score"], ana, cfg)
  amp = amp * ((1.0 - cfg.dynamicRange) + cfg.dynamicRange * intensity)
  boost = 1.0 + (cfg.accentExt - 1.0) * accent
  ext = _extension(amp, arr["seeds"], arr["bandWidth"], cfg, size[1]) * boost
  maxExt = _extension(np.ones_like(amp), arr["seeds"], arr["bandWidth"], cfg, size[1]) * cfg.accentExt
  color = _colors(p0, p1, arr["seeds"], cfg, rgb)
  directions = _directions(arr, unit, cfg.extendMode, size)

  faces = _faceInstances(arr, unit, ext, maxExt, amp, color, directions, cfg, size)
  lines = _lineInstances(arr, unit, ext, amp, color, directions, cfg)
  return _concat(faces, cfg.maxInstances, FACE_STRIDE), _concat(lines, cfg.maxInstances, STRIDE)
