"""ビートと帯域エネルギーから各線分の伸長量・色・不透明度を決め、描画インスタンスにする。"""

from __future__ import annotations

import cv2
import numpy as np

# インスタンス 1 件 = [p0x, p0y, p1x, p1y, width, r, g, b, alpha, fade]
STRIDE = 10

MIN_SEGMENT_PX = 1e-3      # これより短い線分は向きが決まらないので捨てる
MIN_EXT_PX = 1.5           # これ未満の伸長は描かない
LEN_REF_RATIO = 0.25       # 線分長による伸長倍率の基準長（画面高に対する比）
LEN_SCALE_MAX = 2.0        # 線分長による伸長倍率の上限
JITTER_HASH = 7.3          # seed から伸長のばらつきを作るための係数
EXTRUDE_ALPHA_GAIN = 1.2   # 押し出しの不透明度の倍率
EXTRUDE_FADE = 1.0         # 押し出しは先端に向けて完全にフェードする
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


def _trackArrays(tracks) -> tuple:
  """トラック群を配列にし、長さがほぼ 0 の線分を除く。"""
  p0 = np.array([tr.p0 for tr in tracks], np.float32).reshape(-1, 2)
  p1 = np.array([tr.p1 for tr in tracks], np.float32).reshape(-1, 2)
  seeds = np.array([tr.seed for tr in tracks], np.float32)
  score = np.array([tr.score for tr in tracks], np.float32)
  length = np.linalg.norm(p1 - p0, axis=1)
  keep = length > MIN_SEGMENT_PX
  return p0[keep], p1[keep], seeds[keep], score[keep], length[keep]


def _amplitude(t: float, seeds, score, ana, cfg) -> np.ndarray:
  """線ごとの発火の強さ 0..1（ビートエンベロープ × 帯域エネルギー × 信頼度）。"""
  env = beatEnvelope(t - seeds * cfg.stagger - cfg.beatOffset, ana.beats, cfg)
  band = float(ana.sample(cfg.energyBand, t))
  return env * (cfg.energyFloor + (1.0 - cfg.energyFloor) * band) * score


def _extension(amp, seeds, length, cfg, height: int) -> np.ndarray:
  """線ごとの伸長量 (px)。"""
  jitter = 1.0 - cfg.extJitter * np.mod(seeds * JITTER_HASH, 1.0)
  ratio = np.clip(length / (LEN_REF_RATIO * height), 0.0, LEN_SCALE_MAX)
  lenScale = (1.0 - cfg.lenBias) + cfg.lenBias * ratio
  return cfg.maxExtRel * height * amp * jitter * lenScale


def _directions(p0, p1, unit, mode: str, size: tuple) -> list:
  """伸ばす向きの一覧を [(符号 (N,), 起点 (N, 2)), ...] で返す。"""
  width, height = size
  if mode == "up":
    # 画像座標は y が下向きなので、unit.y <= 0 なら p0 -> p1 が上向き
    sign = np.where(unit[:, 1] <= 0.0, 1.0, -1.0).astype(np.float32)
    return [(sign, np.where(sign[:, None] > 0, p1, p0))]
  if mode == "out":
    center = np.array([width * 0.5, height * 0.5], np.float32)
    mid = (p0 + p1) * 0.5
    sign = np.where(np.sum(unit * (mid - center), axis=1) >= 0.0, 1.0, -1.0).astype(np.float32)
    return [(sign, np.where(sign[:, None] > 0, p1, p0))]
  one = np.ones(p0.shape[0], np.float32)
  if mode == "both":
    return [(one, p1), (-one, p0)]
  return [(one, p1)]  # forward


def _colors(p0, p1, seeds, cfg, rgb) -> np.ndarray:
  """線の色を決める（palette か、元映像から拾う frame）。"""
  if cfg.colorMode == "frame" and rgb is not None:
    return _sampleFrameColor(rgb, (p0 + p1) * 0.5)
  return _palette(seeds, cfg)


def _extensionInstances(unit, ext, amp, color, directions, cfg) -> tuple[list, list]:
  """伸長部分の押し出しインスタンスと光の線インスタンスを作る。"""
  extrude, glow = [], []
  live = ext > MIN_EXT_PX
  if not live.any():
    return extrude, glow
  for sign, anchor in directions:
    tip = anchor + unit * (sign * ext)[:, None]
    a, b, c, al = anchor[live], tip[live], color[live], amp[live]
    if cfg.smear > 0.0:
      # 押し出しの色はシェーダ側で元映像の断面に置き換わるので白で渡す
      extrude.append(packInstances(
        a, b, cfg.extrudeWidth, np.ones_like(c),
        np.clip(al * EXTRUDE_ALPHA_GAIN, 0.0, 1.0), EXTRUDE_FADE,
      ))
    glow.append(packInstances(
      a, b, cfg.lineWidth, c,
      np.clip(al, 0.0, 1.0) * GLOW_ALPHA_GAIN, GLOW_FADE,
    ))
  return extrude, glow


def _concat(parts: list, limit: int) -> np.ndarray:
  """インスタンス配列を連結し、上限件数で切る。"""
  if not parts:
    return np.zeros((0, STRIDE), np.float32)
  return np.concatenate(parts, axis=0)[:limit]


def buildInstances(tracks, t: float, ana, cfg, size: tuple, rgb=None) -> tuple:
  """トラック群から描画インスタンス（押し出し用, グロー用）を作る。"""
  empty = np.zeros((0, STRIDE), np.float32)
  if not tracks:
    return empty, empty
  p0, p1, seeds, score, length = _trackArrays(tracks)
  if p0.shape[0] == 0:
    return empty, empty

  unit = (p1 - p0) / length[:, None]
  amp = _amplitude(t, seeds, score, ana, cfg)
  ext = _extension(amp, seeds, length, cfg, size[1])
  color = _colors(p0, p1, seeds, cfg, rgb)
  directions = _directions(p0, p1, unit, cfg.extendMode, size)
  extrude, glow = _extensionInstances(unit, ext, amp, color, directions, cfg)

  # 元の辺そのものを薄く光らせる
  edgeAlpha = np.clip(cfg.baseAlpha * (EDGE_ALPHA_FLOOR + (1.0 - EDGE_ALPHA_FLOOR) * amp), 0.0, 1.0)
  glow.append(packInstances(p0, p1, cfg.lineWidth * EDGE_WIDTH_RATIO, color, edgeAlpha, EDGE_FADE))
  return _concat(extrude, cfg.maxInstances), _concat(glow, cfg.maxInstances)
