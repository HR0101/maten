"""空撮映像からビルの辺を線分として検出し、時間方向に追跡して安定化させる。

検出は数フレームに 1 回に間引き、間のフレームは端点をオプティカルフローで運ぶ。
検出結果は既存トラックへ対応付けて EMA で滑らかに寄せるので、線がチラつかない。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import cv2
import numpy as np

# --- FastLineDetector ---
FLD_DISTANCE_THRESHOLD = 1.414  # 線分に属するとみなす点の最大距離 (px)
FLD_CANNY_LOW = 50.0
FLD_CANNY_HIGH = 150.0
FLD_CANNY_APERTURE = 3

# --- フォールバック（Canny + HoughLinesP）---
HOUGH_CANNY_LOW = 60
HOUGH_CANNY_HIGH = 160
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
RNG_SEED = 1234


@dataclass
class Track:
  p0: np.ndarray   # 端点（座標系は呼び出し側による）
  p1: np.ndarray
  score: float
  seed: float      # 0..1 の乱数。発火のずらしや色のばらつきに使う
  tid: int
  missed: int = 0
  age: int = 0


def _asSegments(res) -> np.ndarray:
  """検出器の出力を (N, 4) の float32 配列に揃える。"""
  if res is None:
    return np.zeros((0, 4), np.float32)
  return np.asarray(res, np.float32).reshape(-1, 4)


def _fldDetector(minLen: int):
  """FastLineDetector を使う検出関数を作る（opencv-contrib が必要）。"""
  fld = cv2.ximgproc.createFastLineDetector(
    length_threshold=int(minLen),
    distance_threshold=FLD_DISTANCE_THRESHOLD,
    canny_th1=FLD_CANNY_LOW,
    canny_th2=FLD_CANNY_HIGH,
    canny_aperture_size=FLD_CANNY_APERTURE,
    do_merge=True,
  )
  return lambda gray: _asSegments(fld.detect(gray))


def _houghDetector(minLen: int):
  """Canny + HoughLinesP を使う検出関数を作る。"""
  def detect(gray):
    edges = cv2.Canny(gray, HOUGH_CANNY_LOW, HOUGH_CANNY_HIGH, apertureSize=3, L2gradient=True)
    res = cv2.HoughLinesP(
      edges, 1, HOUGH_THETA,
      threshold=HOUGH_THRESHOLD,
      minLineLength=int(minLen),
      maxLineGap=HOUGH_MAX_GAP,
    )
    return _asSegments(res)
  return detect


def makeDetector(minLen: int):
  """FastLineDetector があれば使い、無ければ Canny + HoughLinesP にフォールバックする。"""
  try:
    return _fldDetector(minLen)
  except (AttributeError, cv2.error) as e:
    print(f"[warn] FastLineDetector を使えないため HoughLinesP で代用します ({e})", file=sys.stderr)
    return _houghDetector(minLen)


def _angles(seg: np.ndarray) -> np.ndarray:
  """線分の向きを 0..pi の角度で返す（始点・終点の入れ替えに依存しない）。"""
  d = seg[:, 2:4] - seg[:, 0:2]
  return np.mod(np.arctan2(d[:, 1], d[:, 0]), np.pi)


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


class LineTracker:
  """線分を時間方向に追跡して安定化させる。"""

  def __init__(self, cfg, frameSize: tuple, activeArea: tuple | None = None):
    self.cfg = cfg
    self.width, self.height = frameSize
    self.scale = max(MIN_PROC_SCALE, min(1.0, cfg.procScale))
    self.procWidth = max(MIN_PROC_PX, int(self.width * self.scale))
    self.procHeight = max(MIN_PROC_PX, int(self.height * self.scale))
    self.minLen = max(MIN_LINE_PX, int(cfg.minLenRel * self.procHeight))
    self.detect = makeDetector(self.minLen)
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
    dets = self.detect(gray)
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

  def _visibleTracks(self) -> list[Track]:
    """表示に足るトラックを出力解像度の座標に戻して返す。"""
    inv = 1.0 / self.scale
    out = []
    for tr in self.tracks:
      if tr.score < self.cfg.minScore or tr.age < 1:
        continue
      out.append(Track(
        p0=tr.p0 * inv, p1=tr.p1 * inv,
        score=tr.score, seed=tr.seed, tid=tr.tid,
        missed=tr.missed, age=tr.age,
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
    self.prevGray = gray
    self.framesSinceReset += 1
    return self._visibleTracks()
