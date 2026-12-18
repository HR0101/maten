"""空撮映像からビルの辺を線分として検出し、時間方向に追跡して安定化させる。

1フレームごとに（あるいは指定間隔で）線分を検出し、Forward-Backward オプティカルフローと
倍角ベクトル (cos 2θ, sin 2θ) EMA で建物の輪郭・面（向き・幅・開放度・模様の濃さ）を精密に追跡する。
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import cv2
import numpy as np

# --- FastLineDetector ---
FLD_DISTANCE_THRESHOLD = 1.414
FLD_CANNY_APERTURE = 3

# --- フォールバック（Canny + HoughLinesP）---
HOUGH_THETA = np.pi / 360.0
HOUGH_THRESHOLD = 55
HOUGH_MAX_GAP = 6

# --- オプティカルフロー (Lucas-Kanade + Forward-Backward 整合性検査) ---
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
LK_FB_MAX_ERR = 2.0
LK_MAX_DISP_RATIO = 0.25

# --- トラック管理 ---
MIN_PROC_SCALE = 0.15
MIN_PROC_PX = 8
MIN_LINE_PX = 8
PREP_BLUR_KSIZE = (3, 3)
NEW_TRACK_SCORE = 0.25
MATCH_SCORE_BONUS = 0.12
LOST_SCORE_DECAY = 0.7
LOST_MISS_PENALTY = 2
MIN_ALIVE_SCORE = 0.05
ANGLE_COST_WEIGHT = 0.5
ANGLE_EPS = 1e-3
BORDER_MARGIN_PX = 3.0
MERGE_ANGLE = 0.08
MERGE_PERP = 3.0
MERGE_GAP = 14.0
RNG_SEED = 1234

# --- ビルの面の推定 ---
PAIR_ANGLE = 0.12
PAIR_OVERLAP = 0.4
FALLBACK_FACE_RATIO = 0.3
SIDE_SAMPLES = 5
SIDE_SAMPLE_START = 0.2
SIDE_SAMPLE_END = 0.8
FACE_WIDTH_GAIN = 0.25
FACE_SIDE_GAIN = 0.3
CONTRAST_SAMPLES = 7
CONTRAST_FAR_RATIO = 0.5
CONTRAST_FAR_MIN = 4.0
CONTRAST_FAR_MAX = 16.0
CONTRAST_GAIN = 0.3
CONTRAST_FLOOR = 24.0
STRENGTH_SAMPLES = 9
STRENGTH_GAIN = 0.3
SOBEL_KSIZE = 3
SOBEL_NORM = 4.0
OPEN_IN_DIST = (2.0, 4.0, 7.0)
OPEN_OUT_DIST = (4.0, 8.0, 12.0)
OPEN_ACROSS = (0.15, 0.45, 0.75)
OPEN_GAIN = 0.3
MIN_SEGMENT_LEN = 1e-3
EPS = 1e-6


def _safeEma(
  prev: float,
  obs: float,
  alpha: float,
  default: float = 0.0,
  lo: float | None = None,
  hi: float | None = None,
) -> float:
  """NaN/Inf 自己修復型 EMA。異常値混入時も次フレームで復旧する。"""
  if not math.isfinite(alpha):
    alpha = 0.0
  alpha = min(max(float(alpha), 0.0), 1.0)
  prevOk = math.isfinite(prev)
  obsOk = math.isfinite(obs)

  if not obsOk:
    val = float(prev) if prevOk else float(default)
  elif not prevOk:
    val = float(obs)
  else:
    val = (1.0 - alpha) * float(prev) + alpha * float(obs)

  if not math.isfinite(val):
    val = float(default) if math.isfinite(default) else 0.0
  if lo is not None and val < lo:
    val = float(lo)
  if hi is not None and val > hi:
    val = float(hi)
  return float(val)


@dataclass
class Track:
  p0: np.ndarray
  p1: np.ndarray
  score: float
  seed: float
  tid: int
  missed: int = 0
  age: int = 0
  faceSide: float = 0.0
  faceWidth: float = 0.0
  contrast: float = 0.0
  strength: float = 0.0
  openStart: float = 0.0
  openEnd: float = 0.0
  detailStart: float = 0.0
  detailEnd: float = 0.0


def _asSegments(res) -> np.ndarray:
  if res is None:
    return np.zeros((0, 4), np.float32)
  arr = np.asarray(res, np.float32).reshape(-1, 4)
  if arr.shape[0] == 0:
    return arr
  return arr[np.isfinite(arr).all(axis=1)]


def _fldDetector(minLen: int, cannyLow: float, cannyHigh: float):
  fld = cv2.ximgproc.createFastLineDetector(
    length_threshold=int(minLen),
    distance_threshold=FLD_DISTANCE_THRESHOLD,
    canny_th1=cannyLow,
    canny_th2=cannyHigh,
    canny_aperture_size=FLD_CANNY_APERTURE,
    do_merge=True,
  )
  return lambda gray: _asSegments(fld.detect(gray))


def _houghDetector(minLen: int, cannyLow: float, cannyHigh: float):
  def detect(gray):
    edges = cv2.Canny(gray, cannyLow, cannyHigh, apertureSize=3, L2gradient=True)
    res = cv2.HoughLinesP(
      edges, 1, HOUGH_THETA,
      threshold=HOUGH_THRESHOLD,
      minLineLength=int(minLen),
      maxLineGap=HOUGH_MAX_GAP,
    )
    return _asSegments(res)
  return detect


def makeDetector(minLen: int, cannyLow: float, cannyHigh: float):
  try:
    return _fldDetector(minLen, cannyLow, cannyHigh)
  except (AttributeError, cv2.error) as e:
    print(f"[warn] FastLineDetector を使えないため HoughLinesP で代用します ({e})", file=sys.stderr)
    return _houghDetector(minLen, cannyLow, cannyHigh)


def _angles(seg: np.ndarray) -> np.ndarray:
  if seg.shape[0] == 0:
    return np.zeros((0,), np.float64)
  d = seg[:, 2:4] - seg[:, 0:2]
  return np.mod(np.arctan2(d[:, 1], d[:, 0]), np.pi)


def _mergeSegments(dets: np.ndarray) -> np.ndarray:
  """倍角ベクトル (cos 2θ, sin 2θ) と周期バケットにより 0/π 境界をまたいでも反転せず統合する。"""
  if dets is None or dets.shape[0] == 0:
    return np.zeros((0, 4), np.float32)
  dets = dets[np.isfinite(dets).all(axis=1)]
  if dets.shape[0] < 2:
    return dets.astype(np.float32)

  d = dets[:, 2:4] - dets[:, 0:2]
  length = np.linalg.norm(d, axis=1).astype(np.float64)
  keep = length >= MIN_SEGMENT_LEN
  dets = dets[keep]
  length = length[keep]
  if dets.shape[0] < 2:
    return dets.astype(np.float32)

  angle = _angles(dets)
  cos2 = np.cos(2.0 * angle)
  sin2 = np.sin(2.0 * angle)
  mids = 0.5 * (dets[:, 0:2] + dets[:, 2:4]).astype(np.float64)

  nbins = max(1, int(round(np.pi / MERGE_ANGLE)))
  binWidth = np.pi / nbins
  angKeys = np.floor(angle / binWidth).astype(np.int64) % nbins

  buckets: dict[int, list[int]] = {}
  for i, k in enumerate(angKeys):
    buckets.setdefault(int(k), []).append(i)

  cos2Thresh = math.cos(2.0 * MERGE_ANGLE)
  order = np.argsort(-length)
  used = np.zeros(dets.shape[0], dtype=bool)
  merged: list[np.ndarray] = []

  for seed in order:
    i = int(seed)
    if used[i]:
      continue
    used[i] = True
    cluster = [i]

    k = int(angKeys[i])
    candIndices: list[int] = []
    for dk in (-1, 0, 1):
      candIndices.extend(buckets.get((k + dk) % nbins, ()))

    ui = np.array([math.cos(angle[i]), math.sin(angle[i])], dtype=np.float64)
    ni = np.array([-ui[1], ui[0]], dtype=np.float64)

    for j in candIndices:
      if used[j]:
        continue
      if cos2[i] * cos2[j] + sin2[i] * sin2[j] < cos2Thresh:
        continue
      dm = mids[j] - mids[i]
      if abs(float(np.dot(dm, ni))) > MERGE_PERP:
        continue

      pi0 = float(np.dot(dets[i, 0:2] - mids[i], ui))
      pi1 = float(np.dot(dets[i, 2:4] - mids[i], ui))
      iMin, iMax = (pi0, pi1) if pi0 <= pi1 else (pi1, pi0)

      pj0 = float(np.dot(dets[j, 0:2] - mids[i], ui))
      pj1 = float(np.dot(dets[j, 2:4] - mids[i], ui))
      jMin, jMax = (pj0, pj1) if pj0 <= pj1 else (pj1, pj0)

      if max(iMin, jMin) - min(iMax, jMax) > MERGE_GAP:
        continue
      used[j] = True
      cluster.append(j)

    if len(cluster) == 1:
      merged.append(dets[i].astype(np.float32))
      continue

    cIdx = np.asarray(cluster, dtype=np.int64)
    w = length[cIdx]
    wSum = float(w.sum())
    if wSum <= EPS:
      merged.append(dets[i].astype(np.float32))
      continue

    cBar = float(np.dot(w, cos2[cIdx]) / wSum)
    sBar = float(np.dot(w, sin2[cIdx]) / wSum)
    r = math.hypot(cBar, sBar)
    if not math.isfinite(r) or r < EPS:
      best = int(cIdx[int(np.argmax(w))])
      thetaHat = float(angle[best])
    else:
      thetaHat = (0.5 * math.atan2(sBar, cBar)) % np.pi

    uHat = np.array([math.cos(thetaHat), math.sin(thetaHat)], dtype=np.float64)
    centroid = (w[:, None] * mids[cIdx]).sum(axis=0) / wSum
    pts = np.vstack([dets[cIdx, 0:2], dets[cIdx, 2:4]]) - centroid
    proj = pts @ uHat
    p0New = centroid + float(proj.min()) * uHat
    p1New = centroid + float(proj.max()) * uHat
    segNew = np.array([p0New[0], p0New[1], p1New[0], p1New[1]], dtype=np.float32)
    if np.isfinite(segNew).all():
      merged.append(segNew)

  if not merged:
    return np.zeros((0, 4), np.float32)
  return np.asarray(merged, np.float32)


def _onSameBorder(dets: np.ndarray, area: tuple, margin: float) -> np.ndarray:
  x0, y0, x1, y1 = area
  xs = dets[:, [0, 2]]
  ys = dets[:, [1, 3]]
  top = np.all(ys <= y0 + margin, axis=1)
  bottom = np.all(ys >= y1 - margin, axis=1)
  left = np.all(xs <= x0 + margin, axis=1)
  right = np.all(xs >= x1 - margin, axis=1)
  return top | bottom | left | right


def _facePartners(p0, p1, length, widthMin, widthMax) -> tuple[np.ndarray, np.ndarray]:
  d = p1 - p0
  unit = d / (length[:, None] + EPS)
  normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
  seg = np.concatenate([p0, p1], axis=1)

  t0 = np.sum((p0[None, :, :] - p0[:, None, :]) * unit[:, None, :], axis=2)
  t1 = np.sum((p1[None, :, :] - p0[:, None, :]) * unit[:, None, :], axis=2)
  lo = np.minimum(t0, t1)
  hi = np.maximum(t0, t1)
  overlap = np.clip(np.minimum(hi, length[:, None]) - np.maximum(lo, 0.0), 0.0, None)
  shorter = np.minimum(length[:, None], length[None, :])

  mid = (p0 + p1) * 0.5
  perp = np.sum((mid[None, :, :] - mid[:, None, :]) * normal[:, None, :], axis=2)
  ang = _angles(seg)
  dang = np.abs(ang[:, None] - ang[None, :])
  dang = np.minimum(dang, np.pi - dang)

  dist = np.abs(perp)
  ok = (dang < PAIR_ANGLE) & (overlap >= PAIR_OVERLAP * shorter)
  ok &= (dist >= widthMin) & (dist <= widthMax[:, None])
  np.fill_diagonal(ok, False)

  cand = np.where(ok, dist, -1.0)
  best = np.argmax(cand, axis=1)
  rows = np.arange(len(best))
  width = np.maximum(cand[rows, best], 0.0)
  side = np.where(perp[rows, best] >= 0.0, 1.0, -1.0)
  return side, width


def _sideMeans(gray, p0, p1, length, distance, samples: int) -> tuple[np.ndarray, np.ndarray]:
  unit = (p1 - p0) / (length[:, None] + EPS)
  normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
  fracs = np.linspace(SIDE_SAMPLE_START, SIDE_SAMPLE_END, samples)
  base = p0[:, None, :] + (p1 - p0)[:, None, :] * fracs[None, :, None]
  offset = normal[:, None, :] * distance[:, None, None]
  h, w = gray.shape[:2]

  def meanLuma(pts):
    ptsClean = np.nan_to_num(pts, nan=0.0, posinf=float(w - 1), neginf=0.0)
    x = np.clip(ptsClean[..., 0].astype(np.int32), 0, w - 1)
    y = np.clip(ptsClean[..., 1].astype(np.int32), 0, h - 1)
    return gray[y, x].astype(np.float32).mean(axis=1)

  return meanLuma(base + offset), meanLuma(base - offset)


def _brighterSide(gray, p0, p1, length, width) -> np.ndarray:
  plus, minus = _sideMeans(gray, p0, p1, length, width * 0.5, SIDE_SAMPLES)
  return np.where(plus >= minus, 1.0, -1.0)


def _edgeStrength(sobel, p0, p1, length) -> np.ndarray:
  del length
  ts = np.linspace(SIDE_SAMPLE_START, SIDE_SAMPLE_END, STRENGTH_SAMPLES)
  pts = p0[:, None, :] + (p1 - p0)[:, None, :] * ts[None, :, None]
  pts = np.nan_to_num(pts, nan=0.0)
  h, w = sobel.shape[:2]
  x = np.clip(pts[..., 0].astype(np.int32), 0, w - 1)
  y = np.clip(pts[..., 1].astype(np.int32), 0, h - 1)
  return np.median(sobel[y, x], axis=1)


def _endStats(gray, p0, p1, length, width, side) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  unit = (p1 - p0) / (length[:, None] + EPS)
  normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1) * side[:, None]
  h, w = gray.shape[:2]
  across = np.asarray(OPEN_ACROSS, np.float32)

  def samples(anchor, direction, dists):
    offsets = normal[:, None, None, :] * (width[:, None] * across[None, :])[:, None, :, None]
    steps = direction[:, None, None, :] * np.asarray(dists, np.float32)[None, :, None, None]
    pts = np.nan_to_num(anchor[:, None, None, :] + steps + offsets, nan=0.0)
    x = np.clip(pts[..., 0].astype(np.int32), 0, w - 1)
    y = np.clip(pts[..., 1].astype(np.int32), 0, h - 1)
    return gray[y, x].astype(np.float32).reshape(anchor.shape[0], -1)

  def stats(anchor, outward):
    inside = samples(anchor, -outward, OPEN_IN_DIST)
    outside = samples(anchor, outward, OPEN_OUT_DIST)
    openness = np.abs(outside.mean(axis=1) - inside.mean(axis=1))
    openness /= (outside.mean(axis=1) + inside.mean(axis=1) + CONTRAST_FLOOR)
    return openness, inside.std(axis=1)

  open0, detail0 = stats(p0, -unit)
  open1, detail1 = stats(p1, unit)
  return open0, open1, detail0, detail1


def _edgeContrast(gray, p0, p1, length, width) -> np.ndarray:
  distance = np.clip(width * CONTRAST_FAR_RATIO, CONTRAST_FAR_MIN, CONTRAST_FAR_MAX)
  plus, minus = _sideMeans(gray, p0, p1, length, distance, CONTRAST_SAMPLES)
  return np.abs(plus - minus) / (plus + minus + CONTRAST_FLOOR)


class LineTracker:
  """線分を時間方向に追跡して安定化させる。"""

  def __init__(self, cfg, frameSize: tuple, activeArea: tuple | None = None):
    self.cfg = cfg
    self.width, self.height = max(2, int(frameSize[0])), max(2, int(frameSize[1]))
    self.scale = max(MIN_PROC_SCALE, min(1.0, float(cfg.procScale)))
    self.procWidth = max(MIN_PROC_PX, int(self.width * self.scale))
    self.procHeight = max(MIN_PROC_PX, int(self.height * self.scale))
    self.minLen = max(MIN_LINE_PX, int(cfg.minLenRel * self.procHeight))
    self.detect = makeDetector(self.minLen, cfg.cannyLow, cfg.cannyHigh)
    self.activeArea = self._toProcArea(activeArea)
    self.tracks: list[Track] = []
    self.prevGray: np.ndarray | None = None
    self.framesSinceReset = 0
    self._nextId = 0
    self._rng = np.random.default_rng(RNG_SEED)

  def _toProcArea(self, area: tuple | None) -> tuple | None:
    if area is None:
      return None
    return tuple(float(v) * self.scale for v in area)

  def _prep(self, grayFull: np.ndarray) -> np.ndarray:
    g = cv2.resize(grayFull, (self.procWidth, self.procHeight), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, PREP_BLUR_KSIZE, 0)

  def _advect(self, gray: np.ndarray) -> None:
    """Forward-Backward LK オプティカルフロー + 4重ガードで端点を精密に追跡する。"""
    if self.prevGray is None or not self.tracks:
      return
    n = len(self.tracks)
    pts = np.concatenate([
      np.array([t.p0 for t in self.tracks], np.float32),
      np.array([t.p1 for t in self.tracks], np.float32),
    ]).reshape(-1, 1, 2)
    if not np.isfinite(pts).all():
      return

    nxt, statusF, _ = cv2.calcOpticalFlowPyrLK(
      self.prevGray, gray, pts, None,
      winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL, criteria=LK_CRITERIA,
    )
    if nxt is None or statusF is None:
      return

    back, statusB, _ = cv2.calcOpticalFlowPyrLK(
      gray, self.prevGray, nxt, None,
      winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL, criteria=LK_CRITERIA,
    )
    nxtArr = nxt.reshape(-1, 2)
    stF = statusF.reshape(-1).astype(bool)
    if back is not None and statusB is not None:
      fbErr = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
      stB = statusB.reshape(-1).astype(bool) & np.isfinite(fbErr) & (fbErr <= LK_FB_MAX_ERR)
    else:
      stB = np.ones(2 * n, dtype=bool)

    diag = math.hypot(float(self.procWidth), float(self.procHeight))
    maxDisp = LK_MAX_DISP_RATIO * diag
    margin = max(16.0, 0.05 * float(max(self.procWidth, self.procHeight)))

    alive = []
    for i, tr in enumerate(self.tracks):
      p0New = nxtArr[i]
      p1New = nxtArr[i + n]
      ok = bool(stF[i] and stF[i + n] and stB[i] and stB[i + n])
      if ok:
        ok = bool(np.isfinite(p0New).all() and np.isfinite(p1New).all())
      if ok:
        ok = (
          -margin <= p0New[0] <= self.procWidth + margin
          and -margin <= p0New[1] <= self.procHeight + margin
          and -margin <= p1New[0] <= self.procWidth + margin
          and -margin <= p1New[1] <= self.procHeight + margin
        )
      if ok:
        d0 = float(np.hypot(p0New[0] - tr.p0[0], p0New[1] - tr.p0[1]))
        d1 = float(np.hypot(p1New[0] - tr.p1[0], p1New[1] - tr.p1[1]))
        ok = (d0 <= maxDisp) and (d1 <= maxDisp)

      if ok:
        tr.p0 = p0New.copy()
        tr.p1 = p1New.copy()
        alive.append(tr)
        continue

      tr.missed += LOST_MISS_PENALTY
      tr.score *= LOST_SCORE_DECAY
      if tr.missed < self.cfg.dropAfter:
        alive.append(tr)
    self.tracks = alive

  def _detectLines(self, gray: np.ndarray) -> np.ndarray:
    dets = _mergeSegments(self.detect(gray))
    if dets.shape[0] == 0:
      return dets
    keep = np.linalg.norm(dets[:, 2:4] - dets[:, 0:2], axis=1) >= self.minLen
    if self.cfg.angleReject > 0.0:
      ang = _angles(dets)
      keep &= np.minimum(ang, np.pi - ang) > self.cfg.angleReject
    if self.activeArea is not None:
      keep &= ~_onSameBorder(dets, self.activeArea, BORDER_MARGIN_PX)
    return dets[keep]

  def _associate(self, dets: np.ndarray) -> dict:
    if not self.tracks or dets.shape[0] == 0:
      return {}
    cfg = self.cfg
    trk = np.array([np.concatenate([t.p0, t.p1]) for t in self.tracks], np.float32)
    trkMid = (trk[:, 0:2] + trk[:, 2:4]) * 0.5
    detMid = (dets[:, 0:2] + dets[:, 2:4]) * 0.5

    dist = np.linalg.norm(trkMid[:, None, :] - detMid[None, :, :], axis=2)
    dang = np.abs(_angles(trk)[:, None] - _angles(dets)[None, :])
    dang = np.minimum(dang, np.pi - dang)

    angleWeight = cfg.matchDist / max(cfg.matchAngle, ANGLE_EPS) * ANGLE_COST_WEIGHT
    cost = dist + dang * angleWeight
    cost[(dist > cfg.matchDist) | (dang > cfg.matchAngle)] = np.inf

    bestTrack = np.argmin(cost, axis=0)
    bestCost = cost[bestTrack, np.arange(cost.shape[1])]
    matches = {}
    for di in np.argsort(bestCost):
      if not np.isfinite(bestCost[di]):
        break
      ti = int(bestTrack[di])
      if ti not in matches:
        matches[ti] = int(di)
    return matches

  def _refine(self, tr: Track, det: np.ndarray) -> None:
    if not np.isfinite(det).all():
      return
    cfg = self.cfg
    a, b = det[0:2].astype(np.float64), det[2:4].astype(np.float64)
    if np.dot(b - a, tr.p1 - tr.p0) < 0:
      a, b = b, a
    g = float(cfg.trackGain)

    dTr = tr.p1.astype(np.float64) - tr.p0.astype(np.float64)
    dDet = b - a
    lenTr = float(np.hypot(dTr[0], dTr[1]))
    lenDet = float(np.hypot(dDet[0], dDet[1]))
    if lenDet < EPS:
      return

    if lenTr >= EPS:
      angTr = float(np.mod(np.arctan2(dTr[1], dTr[0]), np.pi))
      angDet = float(np.mod(np.arctan2(dDet[1], dDet[0]), np.pi))
      c2 = (1.0 - g) * math.cos(2.0 * angTr) + g * math.cos(2.0 * angDet)
      s2 = (1.0 - g) * math.sin(2.0 * angTr) + g * math.sin(2.0 * angDet)
      angSmooth = (0.5 * math.atan2(s2, c2)) % np.pi if math.hypot(c2, s2) >= EPS else angDet
      u = np.array([math.cos(angSmooth), math.sin(angSmooth)], dtype=np.float64)
      if np.dot(u, dDet) < 0.0:
        u = -u
      mid = (1.0 - g) * (0.5 * (tr.p0 + tr.p1)) + g * (0.5 * (a + b))
      halfLen = 0.5 * _safeEma(lenTr, lenDet, g, default=lenDet, lo=MIN_SEGMENT_LEN)
      p0New = (mid - halfLen * u).astype(np.float32)
      p1New = (mid + halfLen * u).astype(np.float32)
    else:
      p0New = ((1.0 - g) * tr.p0 + g * a).astype(np.float32)
      p1New = ((1.0 - g) * tr.p1 + g * b).astype(np.float32)

    if np.isfinite(p0New).all() and np.isfinite(p1New).all():
      tr.p0 = p0New
      tr.p1 = p1New
    tr.score = min(1.0, tr.score * cfg.trackDecay + (1.0 - cfg.trackDecay) + MATCH_SCORE_BONUS)
    tr.missed = 0
    tr.age += 1

  def _decay(self, tracks: list[Track]) -> None:
    for tr in tracks:
      tr.missed += 1
      tr.score *= self.cfg.trackDecay

  def _spawn(self, dets: np.ndarray, matched: set) -> None:
    room = self.cfg.maxTracks - len(self.tracks)
    if room <= 0:
      return
    fresh = [i for i in range(dets.shape[0]) if i not in matched]
    self._rng.shuffle(fresh)
    for i in fresh[:room]:
      d = dets[i]
      if not np.isfinite(d).all():
        continue
      self.tracks.append(Track(
        p0=d[0:2].copy(), p1=d[2:4].copy(),
        score=NEW_TRACK_SCORE, seed=float(self._rng.random()), tid=self._nextId,
      ))
      self._nextId += 1

  def _prune(self) -> None:
    cfg = self.cfg
    self.tracks = [t for t in self.tracks
                   if t.missed < cfg.dropAfter and t.score > MIN_ALIVE_SCORE]
    if len(self.tracks) > cfg.maxTracks:
      self.tracks.sort(key=lambda t: -t.score)
      self.tracks = self.tracks[:cfg.maxTracks]

  def _match(self, dets: np.ndarray) -> None:
    matches = self._associate(dets) if dets.shape[0] else {}
    for ti, di in matches.items():
      self._refine(self.tracks[ti], dets[di])
    self._decay([t for i, t in enumerate(self.tracks) if i not in matches])
    if dets.shape[0]:
      self._spawn(dets, set(matches.values()))
    self._prune()

  def _gradient(self, gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, PREP_BLUR_KSIZE, 0).astype(np.float32)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, SOBEL_KSIZE)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, SOBEL_KSIZE)
    return cv2.magnitude(gx, gy) / SOBEL_NORM

  def _estimateFaces(self, gray: np.ndarray) -> None:
    if not self.tracks:
      return
    cfg = self.cfg
    p0 = np.array([t.p0 for t in self.tracks], np.float32)
    p1 = np.array([t.p1 for t in self.tracks], np.float32)
    length = np.maximum(np.linalg.norm(p1 - p0, axis=1), MIN_SEGMENT_LEN)
    widthMin = cfg.faceMinWidth * self.scale
    widthMax = np.maximum(
      np.minimum(cfg.faceMaxRel * length, cfg.faceMaxHeightRel * self.procHeight), widthMin)

    pairSide, pairWidth = _facePartners(p0, p1, length, widthMin, widthMax)
    fallbackWidth = np.clip(FALLBACK_FACE_RATIO * length, widthMin, widthMax)
    lightSide = _brighterSide(gray, p0, p1, length, fallbackWidth)
    found = pairWidth > 0.0
    side = np.where(found, pairSide, lightSide)
    width = np.where(found, pairWidth, fallbackWidth)
    contrast = _edgeContrast(gray, p0, p1, length, width)
    openStart, openEnd, detailStart, detailEnd = _endStats(gray, p0, p1, length, width, side)
    strength = _edgeStrength(self._gradient(gray), p0, p1, length)

    for tr, s, w, c, o0, o1, d0, d1, st in zip(
        self.tracks, side, width, contrast, openStart, openEnd, detailStart, detailEnd, strength):
      if tr.faceWidth <= 0.0:
        tr.faceSide = _safeEma(0.0, float(s), 1.0, default=1.0, lo=-1.0, hi=1.0)
        tr.faceWidth = _safeEma(0.0, float(w), 1.0, default=float(widthMin), lo=0.0)
        tr.contrast = _safeEma(0.0, float(c), 1.0, default=0.0, lo=0.0, hi=1.0)
        tr.openStart = _safeEma(0.0, float(o0), 1.0, default=0.0, lo=0.0, hi=1.0)
        tr.openEnd = _safeEma(0.0, float(o1), 1.0, default=0.0, lo=0.0, hi=1.0)
        tr.detailStart = _safeEma(0.0, float(d0), 1.0, default=0.0, lo=0.0)
        tr.detailEnd = _safeEma(0.0, float(d1), 1.0, default=0.0, lo=0.0)
        tr.strength = _safeEma(0.0, float(st), 1.0, default=0.0, lo=0.0)
        continue
      tr.faceSide = _safeEma(tr.faceSide, float(s), FACE_SIDE_GAIN, default=1.0, lo=-1.0, hi=1.0)
      tr.faceWidth = _safeEma(tr.faceWidth, float(w), FACE_WIDTH_GAIN, default=float(widthMin), lo=0.0)
      tr.contrast = _safeEma(tr.contrast, float(c), CONTRAST_GAIN, default=0.0, lo=0.0, hi=1.0)
      tr.openStart = _safeEma(tr.openStart, float(o0), OPEN_GAIN, default=0.0, lo=0.0, hi=1.0)
      tr.openEnd = _safeEma(tr.openEnd, float(o1), OPEN_GAIN, default=0.0, lo=0.0, hi=1.0)
      tr.detailStart = _safeEma(tr.detailStart, float(d0), OPEN_GAIN, default=0.0, lo=0.0)
      tr.detailEnd = _safeEma(tr.detailEnd, float(d1), OPEN_GAIN, default=0.0, lo=0.0)
      tr.strength = _safeEma(tr.strength, float(st), STRENGTH_GAIN, default=0.0, lo=0.0)

  def _visibleTracks(self) -> list[Track]:
    inv = 1.0 / self.scale
    out = []
    for tr in self.tracks:
      if tr.score < self.cfg.minScore or tr.age < 1:
        continue
      if tr.strength < self.cfg.minEdgeStrength:
        continue
      if tr.contrast < self.cfg.minContrast:
        continue
      if max(tr.openStart, tr.openEnd) < self.cfg.minEndOpen:
        continue
      p0 = tr.p0 * inv
      p1 = tr.p1 * inv
      if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
        continue
      out.append(Track(
        p0=p0, p1=p1,
        score=tr.score, seed=tr.seed, tid=tr.tid,
        missed=tr.missed, age=tr.age,
        faceSide=tr.faceSide, faceWidth=tr.faceWidth * inv, contrast=tr.contrast,
        openStart=tr.openStart, openEnd=tr.openEnd, strength=tr.strength,
        detailStart=tr.detailStart, detailEnd=tr.detailEnd,
      ))
    return out

  def reset(self) -> None:
    self.tracks = []
    self.prevGray = None
    self.framesSinceReset = 0

  def update(self, grayFull: np.ndarray, cut: bool = False) -> list[Track]:
    if cut:
      self.reset()
    gray = self._prep(grayFull)
    self._advect(gray)
    if self.framesSinceReset % max(1, int(self.cfg.detectEvery)) == 0:
      self._match(self._detectLines(gray))
      self._estimateFaces(gray)
    self.prevGray = gray
    self.framesSinceReset += 1
    return self._visibleTracks()
