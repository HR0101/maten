"""ビートと帯域エネルギーから各辺の伸長量を決め、ビルの面の押し出しと光の線を描画インスタンスにする。

面の押し出しは、辺に接するビルの面を帯として切り出し、辺の延長方向へ伸ばしたもの。
伸びた部分には、辺の端の断面（帯の幅ぶんの画素）を延長方向へ線状に引き伸ばした模様が貼られる。
stretchDepth を大きくすると、断面ではなく奥行きのある外壁を引き伸ばすようになる。
"""

from __future__ import annotations

import cv2
import numpy as np

# 光の線のインスタンス 1 件 = [p0x, p0y, p1x, p1y, width, r, g, b, alpha, fade]
STRIDE = 10
# 面の押し出しのインスタンス 1 件 = [起点x, 起点y, 先端x, 先端y, 帯の内側, 帯の外側, 模様の奥行き, alpha, r, g, b]
FACE_STRIDE = 11

MIN_SEGMENT_PX = 1e-3      # これより短い線分は向きが決まらないので捨てる
MIN_EXT_PX = 1.5           # これ未満の伸長は描かない
MIN_EXT_RATIO = 0.15       # 面の幅に対してこの割合より短い伸長は、細長くなるので描かない
EXT_RAMP = 2.5             # 拍の強さに対する伸長の立ち上がり。早く正方形まで伸ばし、あとは薄れて消える
JITTER_HASH = 7.3          # seed から伸長のばらつきを作るための係数
FACE_ALPHA_GAIN = 3.0      # 面の不透明度の倍率（弱い拍でも短く、しかし不透明に伸ばす）
FACE_EDGE_MARGIN = 1.0     # 面の帯を辺の反対側へはみ出させる幅 (px)。辺そのものの画素も含めるため
FALLBACK_FACE_RATIO = 0.3  # 面の幅が未推定のときの幅（辺の長さ比）
OCCUPANCY_SCALE = 8        # 重なり判定に使う占有マップの縮小率
GLOW_ALPHA_GAIN = 0.9      # 伸びる光の線の不透明度の倍率
GLOW_FADE = 0.85
EDGE_WIDTH_RATIO = 0.8     # 元の辺を光らせる線の太さ（lineWidth 比）
EDGE_ALPHA_FLOOR = 0.3     # 元の辺はビートが無くてもこの割合で光る
EDGE_FADE = 0.0
ATTACK_EPS = 1e-4
DECAY_EPS = 1e-3
MIN_BEAT_SPAN = 1e-3       # ビート間隔の下限 (秒)
HOLD_DROP = 0.25           # hold 形状で次のビートまでに落ちる量
HUE_DEGREES = 360.0        # OpenCV の float HSV は色相を度数で扱う


def beatEnvelope(t, beats: np.ndarray, cfg) -> np.ndarray:
  """直近のビートからの経過時間に応じた 0..1 のエンベロープを返す（ベクトル化）。"""
  t = np.atleast_1d(np.asarray(t, np.float64))
  if beats.size == 0:
    return np.zeros_like(t, dtype=np.float32)

  idx = np.searchsorted(beats, t, side="right") - 1
  valid = idx >= 0
  idx = np.clip(idx, 0, beats.size - 1)
  dt = t - beats[idx]
  nxt = np.clip(idx + 1, 0, beats.size - 1)
  span = np.maximum(beats[nxt] - beats[idx], MIN_BEAT_SPAN)

  if cfg.envShape == "saw":
    env = np.clip(dt / span, 0.0, 1.0)
  elif cfg.envShape == "hold":
    env = np.clip(1.0 - HOLD_DROP * (dt / span), 0.0, 1.0)
  else:  # spike
    attack = max(cfg.attack, ATTACK_EPS)
    env = np.where(
      dt < attack,
      np.clip(dt / attack, 0.0, 1.0),
      np.exp(-(dt - attack) / max(cfg.decay, DECAY_EPS)),
    )

  env = np.where(valid, env, 0.0)
  return np.power(np.clip(env, 0.0, 1.0), cfg.curve).astype(np.float32)


def packInstances(p0, p1, width, color, alpha, fade) -> np.ndarray:
  """描画インスタンス配列 (N, STRIDE) を組み立てる。スカラーは全件に適用される。"""
  n = p0.shape[0]
  out = np.empty((n, STRIDE), np.float32)
  out[:, 0:2] = p0
  out[:, 2:4] = p1
  out[:, 4] = width
  out[:, 5:8] = color
  out[:, 8] = alpha
  out[:, 9] = fade
  return out


def packFaces(anchor, tip, band0, band1, depth, alpha, color) -> np.ndarray:
  """面の押し出しインスタンス配列 (N, FACE_STRIDE) を組み立てる。"""
  n = anchor.shape[0]
  out = np.empty((n, FACE_STRIDE), np.float32)
  out[:, 0:2] = anchor
  out[:, 2:4] = tip
  out[:, 4] = band0
  out[:, 5] = band1
  out[:, 6] = depth
  out[:, 7] = alpha
  out[:, 8:11] = color
  return out


def _palette(seeds: np.ndarray, cfg) -> np.ndarray:
  """基準色相の周りに seed でばらつかせたパレット色 (N, 3) を返す。"""
  hues = np.mod(cfg.hue + (seeds - 0.5) * cfg.hueSpread, 1.0)
  hsv = np.stack([
    hues * HUE_DEGREES,
    np.full_like(hues, cfg.saturation),
    np.ones_like(hues),
  ], axis=1).astype(np.float32)
  return cv2.cvtColor(hsv.reshape(-1, 1, 3), cv2.COLOR_HSV2RGB).reshape(-1, 3)


def _sampleFrameColor(rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
  """元映像の色を拾い、最大チャンネルが 1 になるよう明るさを揃える。"""
  h, w = rgb.shape[:2]
  x = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
  y = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)
  c = rgb[y, x].astype(np.float32) / 255.0
  mx = c.max(axis=1, keepdims=True) + 1e-5
  return np.clip(c / mx, 0.0, 1.0)


def _density(cfg, intensity: float) -> float:
  """盛り上がりに応じて、伸ばす辺の割合を決める（静かな場面では少なく）。"""
  low = 1.0 - cfg.dynamicRange
  return float(np.clip(cfg.topRatio * (low + cfg.dynamicRange * intensity), 0.0, 1.0))


def _trackArrays(tracks, cfg, height: int, intensity: float) -> dict:
  """トラック群を配列にし、小さすぎる辺・面を捨てて、短い順に並べたうえで長い辺から topRatio だけ残す。

  短い順に並べるのは、長い辺の面を手前に描くため。
  """
  arr = {
    "p0": np.array([tr.p0 for tr in tracks], np.float32).reshape(-1, 2),
    "p1": np.array([tr.p1 for tr in tracks], np.float32).reshape(-1, 2),
    "seeds": np.array([tr.seed for tr in tracks], np.float32),
    "score": np.array([tr.score for tr in tracks], np.float32),
    "faceSide": np.array([tr.faceSide for tr in tracks], np.float32),
    "faceWidth": np.array([tr.faceWidth for tr in tracks], np.float32),
    "openStart": np.array([tr.openStart for tr in tracks], np.float32),
    "openEnd": np.array([tr.openEnd for tr in tracks], np.float32),
    "detailStart": np.array([tr.detailStart for tr in tracks], np.float32),
    "detailEnd": np.array([tr.detailEnd for tr in tracks], np.float32),
  }
  arr["length"] = np.linalg.norm(arr["p1"] - arr["p0"], axis=1)
  # 実際に描く帯の幅。細い面や短い辺でも、長さに見合った幅まで広げて正方形に近づける
  raw = np.where(arr["faceWidth"] > 0.0, arr["faceWidth"], arr["length"] * FALLBACK_FACE_RATIO)
  raw = np.maximum(raw, arr["length"] * cfg.bandLengthRatio)
  arr["bandWidth"] = np.clip(raw, cfg.faceMinWidth, cfg.faceMaxHeightRel * height)
  # 短い辺と小さい面は、伸ばしても細かいゴミになるので最初から外す
  big = (arr["length"] >= max(MIN_SEGMENT_PX, cfg.minEdgeRel * height))
  big &= (arr["bandWidth"] >= cfg.minFaceRel * height)
  keep = np.flatnonzero(big)
  order = keep[np.argsort(arr["length"][keep], kind="stable")]
  used = max(1, int(np.ceil(order.size * _density(cfg, intensity)))) if order.size else 0
  order = order[order.size - used:]
  return {k: v[order] for k, v in arr.items()}


def _amplitude(t: float, seeds, score, ana, cfg) -> np.ndarray:
  """線ごとの発火の強さ 0..1（ビートエンベロープ × 帯域エネルギー × 信頼度）。"""
  env = beatEnvelope(t - seeds * cfg.stagger - cfg.beatOffset, ana.beats, cfg)
  band = float(ana.sample(cfg.energyBand, t))
  return env * (cfg.energyFloor + (1.0 - cfg.energyFloor) * band) * score


def _extension(amp, seeds, bandWidth, cfg, height: int) -> np.ndarray:
  """線ごとの伸長量 (px)。帯の幅の extAspect 倍まで伸ばすので、伸びた部分は正方形に近くなる。"""
  jitter = 1.0 - cfg.extJitter * np.mod(seeds * JITTER_HASH, 1.0)
  full = np.minimum(bandWidth * cfg.extAspect, cfg.maxExtRel * height)
  # 拍が来たら一気に正方形まで伸ばし、消えるときは長さではなく不透明度で消す
  return full * np.clip(amp * EXT_RAMP, 0.0, 1.0) * jitter


def _directions(arr, unit, mode: str, size: tuple) -> list:
  """伸ばす向きの一覧を [(符号, 起点, 端の開き具合, 元の模様の濃さ), ...] で返す（各要素は (N,) 配列）。"""
  p0, p1 = arr["p0"], arr["p1"]
  openStart, openEnd = arr["openStart"], arr["openEnd"]
  detailStart, detailEnd = arr["detailStart"], arr["detailEnd"]
  width, height = size
  if mode in ("up", "out"):
    if mode == "up":
      # 画像座標は y が下向きなので、unit.y <= 0 なら p0 -> p1 が上向き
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
  return [(one, p1, openEnd, detailEnd)]  # forward


def _colors(p0, p1, seeds, cfg, rgb) -> np.ndarray:
  """単色で描くときの色を決める（palette か、元映像から拾う frame）。"""
  if cfg.colorMode == "frame" and rgb is not None:
    return _sampleFrameColor(rgb, (p0 + p1) * 0.5)
  return _palette(seeds, cfg)


def _faceBands(sign, faceSide, bandWidth) -> tuple[np.ndarray, np.ndarray]:
  """面の帯の範囲を、伸ばす向きの左法線に対する符号付き距離 (内側, 外側) で返す。

  面は p0->p1 の左法線に対して faceSide 側にある。逆向きに伸ばすときは法線も反転するので sign を掛ける。
  """
  side = np.where(faceSide >= 0.0, 1.0, -1.0)
  near = sign * side * -FACE_EDGE_MARGIN
  far = sign * side * bandWidth
  return np.minimum(near, far), np.maximum(near, far)


def _bandCorners(anchor, unit, sign, ext, band0, band1) -> np.ndarray:
  """押し出した帯の四隅 (N, 4, 2) を返す。"""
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
  """占有マップに帯を置けるか試し、置けたらマップに書き込んで True を返す。"""
  height, width = occupancy.shape
  x0 = max(0, int(np.floor(poly[:, 0].min())))
  y0 = max(0, int(np.floor(poly[:, 1].min())))
  x1 = min(width, int(np.ceil(poly[:, 0].max())) + 1)
  y1 = min(height, int(np.ceil(poly[:, 1].max())) + 1)
  if x1 <= x0 or y1 <= y0:
    return False   # 画面の外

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
  """長い辺から順に、既に置いた帯と重ならないものだけを選ぶ (方向, トラック) の真偽値を返す。

  判定にはビートの強さによらない最大の伸長時の形を使うので、拍ごとに選ばれ方が変わらない。
  """
  count = footprints[0].shape[0]
  keep = np.zeros((len(footprints), count), bool)
  occupancy = np.zeros((max(1, size[1] // OCCUPANCY_SCALE), max(1, size[0] // OCCUPANCY_SCALE)), np.uint8)
  for i in range(count - 1, -1, -1):   # 配列は短い順なので、長い辺から順に置く
    for d, corners in enumerate(footprints):
      if allowed[d, i]:
        keep[d, i] = _tryPlace(occupancy, corners[i] / OCCUPANCY_SCALE, cfg.maxOverlap)
  return keep


def _faceInstances(arr, unit, ext, maxExt, amp, color, directions, cfg, size) -> list:
  """ビルの面を辺の延長方向へ押し出すインスタンスを作る。"""
  # 伸長が面の幅に対して短すぎる間は、細長い帯になるので描かない
  live = (ext > MIN_EXT_PX) & (ext >= MIN_EXT_RATIO * arr["bandWidth"])
  if not live.any():
    return []
  bands = [_faceBands(sign, arr["faceSide"], arr["bandWidth"]) for sign, _, _, _ in directions]
  # 建物の外へ抜けていて、かつ引き伸ばす模様がある端からだけ伸ばす
  allowed = np.stack([(openness >= cfg.minEndOpen) & (detail >= cfg.minSourceDetail)
                      for _, _, openness, detail in directions])
  if cfg.avoidOverlap:
    footprints = [_bandCorners(anchor, unit, sign, maxExt, band0, band1)
                  for (sign, anchor, _, _), (band0, band1) in zip(directions, bands)]
    keep = _selectNonOverlapping(footprints, allowed, size, cfg)
  else:
    keep = allowed

  # 伸びた長さ ext に、辺の端から depth までの外壁を引き伸ばして貼る（depth は辺の長さを超えない）
  # depth が 0 なら断面 1 本だけを引き伸ばすので、模様は延長方向の線になる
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
  """伸びた面に沿う光の線と、元の辺を光らせる線を作る（どちらも強さ 0 なら作らない）。"""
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
  """インスタンス配列を連結し、上限件数で切る。"""
  if not parts:
    return np.zeros((0, stride), np.float32)
  return np.concatenate(parts, axis=0)[:limit]


def buildInstances(tracks, t: float, ana, cfg, size: tuple, rgb=None,
                   intensity: float = 1.0, accent: float = 0.0) -> tuple:
  """トラック群から描画インスタンス（面の押し出し用, 光の線用）を作る。

  intensity は曲の盛り上がり 0..1。静かな場面では伸びる面を減らし、短く、薄くする。
  """
  emptyFaces = np.zeros((0, FACE_STRIDE), np.float32)
  emptyLines = np.zeros((0, STRIDE), np.float32)
  if not tracks:
    return emptyFaces, emptyLines
  arr = _trackArrays(tracks, cfg, size[1], intensity)
  if arr["p0"].shape[0] == 0:
    return emptyFaces, emptyLines

  p0, p1, length = arr["p0"], arr["p1"], arr["length"]
  unit = (p1 - p0) / length[:, None]
  amp = _amplitude(t, arr["seeds"], arr["score"], ana, cfg)
  amp = amp * ((1.0 - cfg.dynamicRange) + cfg.dynamicRange * intensity)
  # サビ頭などの段差では、ひと回り大きく伸ばす
  boost = 1.0 + (cfg.accentExt - 1.0) * accent
  ext = _extension(amp, arr["seeds"], arr["bandWidth"], cfg, size[1]) * boost
  # 重なり判定は、拍の強さが最大のときの形（amp=1）で行う
  maxExt = _extension(np.ones_like(amp), arr["seeds"], arr["bandWidth"], cfg, size[1]) * cfg.accentExt
  color = _colors(p0, p1, arr["seeds"], cfg, rgb)
  directions = _directions(arr, unit, cfg.extendMode, size)

  faces = _faceInstances(arr, unit, ext, maxExt, amp, color, directions, cfg, size)
  lines = _lineInstances(arr, unit, ext, amp, color, directions, cfg)
  return _concat(faces, cfg.maxInstances, FACE_STRIDE), _concat(lines, cfg.maxInstances, STRIDE)
