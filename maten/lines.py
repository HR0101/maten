"""空撮映像からビルの辺を線分として検出し、時間方向に追跡して安定化させる。

検出は数フレームに 1 回に間引き、間のフレームは端点をオプティカルフローで運ぶ。
検出結果は既存トラックへ対応付けて EMA で滑らかに寄せるので、線がチラつかない。
あわせて、各辺に接するビルの面（辺のどちら側に、どれだけの幅で広がるか）を推定する。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import cv2
import numpy as np

# --- FastLineDetector ---
FLD_DISTANCE_THRESHOLD = 1.414  # 線分に属するとみなす点の最大距離 (px)
FLD_CANNY_APERTURE = 3

# --- フォールバック（Canny + HoughLinesP）---
HOUGH_THETA = np.pi / 360.0
HOUGH_THRESHOLD = 55
HOUGH_MAX_GAP = 6

# --- オプティカルフロー (Lucas-Kanade) ---
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)

# --- トラック管理 ---
MIN_PROC_SCALE = 0.15
MIN_PROC_PX = 8           # 検出画像の最小辺 (px)
MIN_LINE_PX = 8           # 検出する線分の最小長 (px)
PREP_BLUR_KSIZE = (3, 3)
NEW_TRACK_SCORE = 0.25    # 新規トラックの初期スコア（1 回マッチするまで表示されない）
MATCH_SCORE_BONUS = 0.12  # マッチしたときのスコア加点
LOST_SCORE_DECAY = 0.7    # フロー追跡に失敗したときのスコア減衰
LOST_MISS_PENALTY = 2     # フロー追跡に失敗したときの見失いカウント加算
MIN_ALIVE_SCORE = 0.05    # これ以下のスコアのトラックは捨てる
ANGLE_COST_WEIGHT = 0.5   # 対応付けコストでの角度差の重み
ANGLE_EPS = 1e-3
BORDER_MARGIN_PX = 3.0    # 黒帯の境界からこの距離以内に両端がある線は境界線とみなす
MERGE_ANGLE = 0.08        # 同じ直線とみなす角度差 (rad)
MERGE_PERP = 3.0          # 同じ直線とみなす法線方向のずれ (px)
MERGE_GAP = 14.0          # 同じ辺として繋ぐ、線分どうしの隙間の上限 (px)
RNG_SEED = 1234

# --- ビルの面の推定 ---
PAIR_ANGLE = 0.12         # 向かい合う辺とみなす角度差の上限 (rad)
PAIR_OVERLAP = 0.4        # 向かい合う辺とみなす、辺どうしの重なりの下限（短い方の長さ比）
FALLBACK_FACE_RATIO = 0.3 # 向かい合う辺が無いときの面の幅（辺の長さ比）
SIDE_SAMPLES = 5          # 面がどちら側にあるかを輝度で判定するときのサンプル数
SIDE_SAMPLE_START = 0.2   # 辺に沿ったサンプル位置の範囲（両端は他の構造に掛かりやすいので避ける）
SIDE_SAMPLE_END = 0.8
FACE_WIDTH_GAIN = 0.25    # 面の幅の EMA 係数（幅が毎フレーム跳ねないように）
FACE_SIDE_GAIN = 0.3      # 面の向きの EMA 係数
CONTRAST_SAMPLES = 7      # 辺の両側の明るさを比べるときのサンプル数
CONTRAST_FAR_RATIO = 0.5  # 明るさを測る距離（面の幅に対する比）
CONTRAST_FAR_MIN = 4.0    # 明るさを測る距離の下限 (px)
CONTRAST_FAR_MAX = 16.0   # 明るさを測る距離の上限 (px)
CONTRAST_GAIN = 0.3       # コントラストの EMA 係数
# 明暗の比を取るときの下駄。暗い場所では輝度差 1〜2 でも比が跳ね上がるので、それを抑える
CONTRAST_FLOOR = 24.0
STRENGTH_SAMPLES = 9      # 辺に沿って勾配の強さを測るサンプル数
STRENGTH_GAIN = 0.3       # 勾配の強さの EMA 係数
SOBEL_KSIZE = 3
SOBEL_NORM = 4.0          # Sobel(ksize=3) の値を輝度差の目安に戻す係数
OPEN_IN_DIST = (2.0, 4.0, 7.0)    # 端点から辺の内側へのサンプル距離 (px)
OPEN_OUT_DIST = (4.0, 8.0, 12.0)  # 端点から辺の外側へのサンプル距離 (px)
OPEN_ACROSS = (0.15, 0.45, 0.75)  # 面の幅に対するサンプル位置
OPEN_GAIN = 0.3                   # openness の EMA 係数
MIN_SEGMENT_LEN = 1e-3


@dataclass
class Track:
  p0: np.ndarray   # 端点（座標系は呼び出し側による）
  p1: np.ndarray
  score: float
  seed: float      # 0..1 の乱数。発火のずらしや色のばらつきに使う
  tid: int
  missed: int = 0
  age: int = 0
  faceSide: float = 0.0   # 面が辺のどちら側にあるか（p0->p1 の左法線方向を正とする EMA 値）
  faceWidth: float = 0.0  # 辺から面の反対側の縁までの幅 (px)。0 は未推定
  contrast: float = 0.0   # 辺の両側の明るさの差 0..1（建物の輪郭か、外壁の模様かの目安）
  strength: float = 0.0   # 辺に沿った勾配の強さ（輝度差の目安）。弱いものは何も無い所の誤検出
  openStart: float = 0.0    # p0 側の端の先が建物の外へ抜けている度合い 0..1
  openEnd: float = 0.0      # p1 側の端の先が建物の外へ抜けている度合い 0..1
  detailStart: float = 0.0  # p0 側で引き伸ばす元の模様の濃さ（輝度のばらつき）
  detailEnd: float = 0.0    # p1 側で引き伸ばす元の模様の濃さ


def _asSegments(res) -> np.ndarray:
  """検出器の出力を (N, 4) の float32 配列に揃える。"""
  if res is None:
    return np.zeros((0, 4), np.float32)
  return np.asarray(res, np.float32).reshape(-1, 4)


def _fldDetector(minLen: int, cannyLow: float, cannyHigh: float):
  """FastLineDetector を使う検出関数を作る（opencv-contrib が必要）。"""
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
  """Canny + HoughLinesP を使う検出関数を作る。"""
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
  """FastLineDetector があれば使い、無ければ Canny + HoughLinesP にフォールバックする。"""
  try:
    return _fldDetector(minLen, cannyLow, cannyHigh)
  except (AttributeError, cv2.error) as e:
    print(f"[warn] FastLineDetector を使えないため HoughLinesP で代用します ({e})", file=sys.stderr)
    return _houghDetector(minLen, cannyLow, cannyHigh)


def _angles(seg: np.ndarray) -> np.ndarray:
  """線分の向きを 0..pi の角度で返す（始点・終点の入れ替えに依存しない）。"""
  d = seg[:, 2:4] - seg[:, 0:2]
  return np.mod(np.arctan2(d[:, 1], d[:, 0]), np.pi)


def _mergeSegments(dets: np.ndarray) -> np.ndarray:
  """同じ直線上にある線分どうしを 1 本に繋ぐ。

  検出器は建物の 1 本の辺を、手前の構造や明るさのむらで細切れに返すことが多い。
  繋いでおくと、辺の長さも面の幅も建物の実際の大きさに近づく。
  """
  if dets.shape[0] < 2:
    return dets
  d = dets[:, 2:4] - dets[:, 0:2]
  length = np.linalg.norm(d, axis=1)
  angle = _angles(dets)
  unit = np.stack([np.cos(angle), np.sin(angle)], axis=1)
  normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
  offset = np.sum(dets[:, 0:2] * normal, axis=1)          # 原点から直線までの符号付き距離
  t0 = np.sum(dets[:, 0:2] * unit, axis=1)
  t1 = np.sum(dets[:, 2:4] * unit, axis=1)
  lo, hi = np.minimum(t0, t1), np.maximum(t0, t1)

  # 角度と法線方向のずれで、同じ直線に乗る線分をまとめる
  key = np.stack([np.round(angle / MERGE_ANGLE), np.round(offset / MERGE_PERP)], axis=1)
  groups = {}
  for i in range(dets.shape[0]):
    groups.setdefault((key[i, 0], key[i, 1]), []).append(i)

  merged = []
  for members in groups.values():
    members.sort(key=lambda i: lo[i])
    runStart, runEnd, runIdx = lo[members[0]], hi[members[0]], [members[0]]
    for i in members[1:]:
      if lo[i] <= runEnd + MERGE_GAP:      # 隙間が小さければ同じ辺として繋ぐ
        runEnd = max(runEnd, hi[i])
        runIdx.append(i)
      else:
        merged.append((runIdx, runStart, runEnd))
        runStart, runEnd, runIdx = lo[i], hi[i], [i]
    merged.append((runIdx, runStart, runEnd))

  out = np.empty((len(merged), 4), np.float32)
  for k, (idx, start, end) in enumerate(merged):
    weight = length[idx] / max(length[idx].sum(), 1e-6)
    u = (unit[idx] * weight[:, None]).sum(axis=0)
    u /= max(np.linalg.norm(u), 1e-6)
    n = np.array([-u[1], u[0]], np.float32)
    r = float((offset[idx] * weight).sum())
    out[k, 0:2] = u * start + n * r
    out[k, 2:4] = u * end + n * r
  return out


def _onSameBorder(dets: np.ndarray, area: tuple, margin: float) -> np.ndarray:
  """両端が同じ境界（黒帯の縁）の近くにある線分、つまり境界そのものを拾った線分を判定する。"""
  x0, y0, x1, y1 = area
  xs = dets[:, [0, 2]]
  ys = dets[:, [1, 3]]
  top = np.all(ys <= y0 + margin, axis=1)
  bottom = np.all(ys >= y1 - margin, axis=1)
  left = np.all(xs <= x0 + margin, axis=1)
  right = np.all(xs >= x1 - margin, axis=1)
  return top | bottom | left | right


def _facePartners(p0, p1, length, widthMin, widthMax) -> tuple[np.ndarray, np.ndarray]:
  """各辺について、向かい合う平行な辺のうち最も遠いもの（幅の上限以内）を探す。

  返り値は (面の向き ±1, 面の幅 px)。相手が見つからない辺の幅は 0。
  """
  d = p1 - p0
  unit = d / length[:, None]
  normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
  seg = np.concatenate([p0, p1], axis=1)

  # 相手の端点を自分の軸へ射影し、辺どうしがどれだけ重なっているかを見る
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
  """辺に沿って何点かサンプリングし、両側の平均輝度（左法線側, 反対側）を返す。"""
  unit = (p1 - p0) / length[:, None]
  normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
  fracs = np.linspace(SIDE_SAMPLE_START, SIDE_SAMPLE_END, samples)
  base = p0[:, None, :] + (p1 - p0)[:, None, :] * fracs[None, :, None]
  offset = normal[:, None, :] * distance[:, None, None]
  h, w = gray.shape[:2]

  def meanLuma(pts):
    x = np.clip(pts[..., 0].astype(np.int32), 0, w - 1)
    y = np.clip(pts[..., 1].astype(np.int32), 0, h - 1)
    return gray[y, x].astype(np.float32).mean(axis=1)

  return meanLuma(base + offset), meanLuma(base - offset)


def _brighterSide(gray, p0, p1, length, width) -> np.ndarray:
  """辺の両側の帯の平均輝度を比べ、明るい側（夜景では灯りのあるビルの面）を ±1 で返す。"""
  plus, minus = _sideMeans(gray, p0, p1, length, width * 0.5, SIDE_SAMPLES)
  return np.where(plus >= minus, 1.0, -1.0)


def _edgeStrength(sobel, p0, p1, length) -> np.ndarray:
  """辺に沿った勾配の強さの中央値を返す。

  ほぼ一様な水面や空でも検出器は線を返すことがあるが、そこは勾配がほとんど無い。
  実際に明暗の段差がある辺だけを残すための指標。
  """
  ts = np.linspace(SIDE_SAMPLE_START, SIDE_SAMPLE_END, STRENGTH_SAMPLES)
  pts = p0[:, None, :] + (p1 - p0)[:, None, :] * ts[None, :, None]
  h, w = sobel.shape[:2]
  x = np.clip(pts[..., 0].astype(np.int32), 0, w - 1)
  y = np.clip(pts[..., 1].astype(np.int32), 0, h - 1)
  return np.median(sobel[y, x], axis=1)


def _endStats(gray, p0, p1, length, width, side) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """辺の両端について、外へ抜けている度合いと、引き伸ばす元の模様の濃さを返す。

  開き具合は、端点のすぐ内側（辺に沿って戻った側）と、すぐ外側（伸ばす側）の明るさの差 0..1。
  屋上や角のように建物がそこで終わっていれば大きく、外壁の模様の途中なら小さい。
  模様の濃さは、内側の帯の輝度のばらつき。水面や空のように何も無い所は小さくなるので、
  引き伸ばしても何も見えない（のっぺりした板が出るだけの）押し出しを避けられる。

  返り値は (p0 側の開き, p1 側の開き, p0 側の模様の濃さ, p1 側の模様の濃さ)。
  """
  unit = (p1 - p0) / length[:, None]
  normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1) * side[:, None]
  h, w = gray.shape[:2]
  across = np.asarray(OPEN_ACROSS, np.float32)

  def samples(anchor, direction, dists):
    offsets = normal[:, None, None, :] * (width[:, None] * across[None, :])[:, None, :, None]
    steps = direction[:, None, None, :] * np.asarray(dists, np.float32)[None, :, None, None]
    pts = anchor[:, None, None, :] + steps + offsets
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
  """辺の少し離れた両側の明るさの差 0..1 を返す。

  建物の輪郭（片側が空や道路、もう片側が外壁）では大きく、外壁の模様や窓の枠のように
  両側とも同じ壁が続く辺では小さくなる。近すぎると窓 1 つぶんの明暗を拾うので、
  面の幅に応じた距離まで離して測る。
  """
  distance = np.clip(width * CONTRAST_FAR_RATIO, CONTRAST_FAR_MIN, CONTRAST_FAR_MAX)
  plus, minus = _sideMeans(gray, p0, p1, length, distance, CONTRAST_SAMPLES)
  return np.abs(plus - minus) / (plus + minus + CONTRAST_FLOOR)


class LineTracker:
  """線分を時間方向に追跡して安定化させる。"""

  def __init__(self, cfg, frameSize: tuple, activeArea: tuple | None = None):
    self.cfg = cfg
    self.width, self.height = frameSize
    self.scale = max(MIN_PROC_SCALE, min(1.0, cfg.procScale))
    self.procWidth = max(MIN_PROC_PX, int(self.width * self.scale))
    self.procHeight = max(MIN_PROC_PX, int(self.height * self.scale))
    self.minLen = max(MIN_LINE_PX, int(cfg.minLenRel * self.procHeight))
    self.detect = makeDetector(self.minLen, cfg.cannyLow, cfg.cannyHigh)
    self.activeArea = self._toProcArea(activeArea)
    self.tracks: list[Track] = []
    self.prevGray = None
    self.framesSinceReset = 0
    self._nextId = 0
    self._rng = np.random.default_rng(RNG_SEED)

  # -- 内部ユーティリティ ----------------------------------------------
  def _toProcArea(self, area: tuple | None) -> tuple | None:
    """出力解像度の有効領域を検出スケールに変換する。"""
    if area is None:
      return None
    return tuple(float(v) * self.scale for v in area)

  def _prep(self, grayFull: np.ndarray) -> np.ndarray:
    """検出・フロー用に縮小して軽くぼかす。"""
    g = cv2.resize(grayFull, (self.procWidth, self.procHeight), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, PREP_BLUR_KSIZE, 0)

  def _advect(self, gray: np.ndarray) -> None:
    """既存トラックの端点をオプティカルフローで移動させる。"""
    if self.prevGray is None or not self.tracks:
      return
    n = len(self.tracks)
    pts = np.concatenate([
      np.array([t.p0 for t in self.tracks], np.float32),
      np.array([t.p1 for t in self.tracks], np.float32),
    ]).reshape(-1, 1, 2)

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(
      self.prevGray, gray, pts, None,
      winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL, criteria=LK_CRITERIA,
    )
    nxt = nxt.reshape(-1, 2)
    status = status.reshape(-1).astype(bool)

    alive = []
    for i, tr in enumerate(self.tracks):
      if status[i] and status[i + n]:
        tr.p0 = nxt[i].copy()
        tr.p1 = nxt[i + n].copy()
        alive.append(tr)
        continue
      tr.missed += LOST_MISS_PENALTY
      tr.score *= LOST_SCORE_DECAY
      if tr.missed < self.cfg.dropAfter:
        alive.append(tr)
    self.tracks = alive

  def _detectLines(self, gray: np.ndarray) -> np.ndarray:
    """線分を検出し、短すぎる線・水平に近い線・黒帯の境界線を除く。"""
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
    """検出線分を既存トラックへ貪欲に対応付け、{トラック番号: 検出番号} を返す。"""
    if not self.tracks:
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
    """マッチした検出線分へ端点を EMA で寄せ、スコアを上げる。"""
    cfg = self.cfg
    a, b = det[0:2], det[2:4]
    # 端点の向きを揃えてから混ぜる（逆向きのまま混ぜると線が縮む）
    if np.dot(b - a, tr.p1 - tr.p0) < 0:
      a, b = b, a
    g = cfg.trackGain
    tr.p0 = ((1.0 - g) * tr.p0 + g * a).astype(np.float32)
    tr.p1 = ((1.0 - g) * tr.p1 + g * b).astype(np.float32)
    tr.score = min(1.0, tr.score * cfg.trackDecay + (1.0 - cfg.trackDecay) + MATCH_SCORE_BONUS)
    tr.missed = 0
    tr.age += 1

  def _decay(self, tracks: list[Track]) -> None:
    """今回マッチしなかったトラックのスコアを下げる。"""
    for tr in tracks:
      tr.missed += 1
      tr.score *= self.cfg.trackDecay

  def _spawn(self, dets: np.ndarray, matched: set) -> None:
    """未マッチの検出線分から新規トラックを作る（上限まで、偏らないよう順序は乱択）。"""
    room = self.cfg.maxTracks - len(self.tracks)
    if room <= 0:
      return
    fresh = [i for i in range(dets.shape[0]) if i not in matched]
    self._rng.shuffle(fresh)
    for i in fresh[:room]:
      d = dets[i]
      self.tracks.append(Track(
        p0=d[0:2].copy(), p1=d[2:4].copy(),
        score=NEW_TRACK_SCORE, seed=float(self._rng.random()), tid=self._nextId,
      ))
      self._nextId += 1

  def _prune(self) -> None:
    """見失い続けたトラックと弱いトラックを捨て、上限数に収める。"""
    cfg = self.cfg
    self.tracks = [t for t in self.tracks
                   if t.missed < cfg.dropAfter and t.score > MIN_ALIVE_SCORE]
    if len(self.tracks) > cfg.maxTracks:
      self.tracks.sort(key=lambda t: -t.score)
      self.tracks = self.tracks[:cfg.maxTracks]

  def _match(self, dets: np.ndarray) -> None:
    """検出結果でトラック群を更新する。"""
    matches = self._associate(dets) if dets.shape[0] else {}
    for ti, di in matches.items():
      self._refine(self.tracks[ti], dets[di])
    self._decay([t for i, t in enumerate(self.tracks) if i not in matches])
    if dets.shape[0]:
      self._spawn(dets, set(matches.values()))
    self._prune()

  def _gradient(self, gray: np.ndarray) -> np.ndarray:
    """勾配の強さの画像を作る（辺が本物かどうかの判定に使う）。"""
    blurred = cv2.GaussianBlur(gray, PREP_BLUR_KSIZE, 0).astype(np.float32)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, SOBEL_KSIZE)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, SOBEL_KSIZE)
    return cv2.magnitude(gx, gy) / SOBEL_NORM

  def _estimateFaces(self, gray: np.ndarray) -> None:
    """各辺に接するビルの面（辺のどちら側に、どれだけの幅で広がるか）を推定して EMA で更新する。

    向かい合う平行な辺があればその間を面とし、無ければ明るい側へ辺の長さに比例した幅をとる。
    """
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
        tr.faceSide, tr.faceWidth, tr.contrast = float(s), float(w), float(c)
        tr.openStart, tr.openEnd, tr.strength = float(o0), float(o1), float(st)
        tr.detailStart, tr.detailEnd = float(d0), float(d1)
        continue
      tr.faceSide += FACE_SIDE_GAIN * (float(s) - tr.faceSide)
      tr.faceWidth += FACE_WIDTH_GAIN * (float(w) - tr.faceWidth)
      tr.contrast += CONTRAST_GAIN * (float(c) - tr.contrast)
      tr.openStart += OPEN_GAIN * (float(o0) - tr.openStart)
      tr.openEnd += OPEN_GAIN * (float(o1) - tr.openEnd)
      tr.detailStart += OPEN_GAIN * (float(d0) - tr.detailStart)
      tr.detailEnd += OPEN_GAIN * (float(d1) - tr.detailEnd)
      tr.strength += STRENGTH_GAIN * (float(st) - tr.strength)

  def _visibleTracks(self) -> list[Track]:
    """表示に足るトラックを出力解像度の座標に戻して返す。"""
    inv = 1.0 / self.scale
    out = []
    for tr in self.tracks:
      if tr.score < self.cfg.minScore or tr.age < 1:
        continue
      # ほぼ一様な水面や空で拾った線は、勾配が弱いので捨てる
      if tr.strength < self.cfg.minEdgeStrength:
        continue
      # 外壁の模様の中の線（両側が同じ壁）は建物の輪郭ではないので伸ばさない
      if tr.contrast < self.cfg.minContrast:
        continue
      # どちらの端も建物の外へ抜けていない辺は、模様の途中の線とみなして捨てる
      if max(tr.openStart, tr.openEnd) < self.cfg.minEndOpen:
        continue
      out.append(Track(
        p0=tr.p0 * inv, p1=tr.p1 * inv,
        score=tr.score, seed=tr.seed, tid=tr.tid,
        missed=tr.missed, age=tr.age,
        faceSide=tr.faceSide, faceWidth=tr.faceWidth * inv, contrast=tr.contrast,
        openStart=tr.openStart, openEnd=tr.openEnd, strength=tr.strength,
        detailStart=tr.detailStart, detailEnd=tr.detailEnd,
      ))
    return out

  # -- 公開 API ----------------------------------------------------------
  def reset(self) -> None:
    """シーンチェンジやループの繋ぎ目で、追跡状態をすべて捨てる。"""
    self.tracks = []
    self.prevGray = None
    self.framesSinceReset = 0

  def update(self, grayFull: np.ndarray, cut: bool = False) -> list[Track]:
    """1 フレーム分進め、表示すべきトラックを返す。cut=True なら直前から追跡を引き継がない。"""
    if cut:
      self.reset()
    gray = self._prep(grayFull)
    self._advect(gray)
    # リセット直後のフレームで必ず検出するよう、リセットからの経過フレームで間引く
    if self.framesSinceReset % self.cfg.detectEvery == 0:
      self._match(self._detectLines(gray))
      self._estimateFaces(gray)
    self.prevGray = gray
    self.framesSinceReset += 1
    return self._visibleTracks()
