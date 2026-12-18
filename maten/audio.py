"""音源からビート時刻と帯域エネルギーを抽出する（オフライン解析なので精度を優先する）。"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import librosa
import numpy as np

from .errors import AudioError

SAMPLE_RATE = 22050        # 解析用のサンプリングレート (Hz)
HOP_LENGTH = 512           # 解析フレームの間隔 (サンプル)
N_FFT = 2048               # STFT の窓長 (サンプル)
SMOOTH_TAPS = 7            # 帯域エネルギーの平滑化に使うハン窓の長さ
NORM_PERCENTILE = 98.0     # 正規化の基準パーセンタイル（突発的なピークに引っ張られないため）
NORM_EPS = 1e-9            # これ以下の基準値は無音とみなす
DEFAULT_START_BPM = 120.0  # テンポ自動推定の初期値

# 帯域名 -> (下限 Hz, 上限 Hz)
BANDS = {
  "low": (20.0, 160.0),
  "mid": (160.0, 2000.0),
  "high": (2000.0, 12000.0),
}


@dataclass
class Analysis:
  sampleRate: int
  duration: float
  tempo: float
  times: np.ndarray   # 解析フレームの時刻 (秒)
  beats: np.ndarray   # ビート時刻 (秒)
  onset: np.ndarray   # オンセット強度 0..1
  bands: dict         # "low" / "mid" / "high" -> 0..1

  def sample(self, name: str, t) -> np.ndarray:
    """帯域エネルギー（name="onset" ならオンセット強度）を任意時刻で線形補間して返す。"""
    arr = self.onset if name == "onset" else self.bands.get(name)
    if arr is None or arr.size == 0 or self.times.size == 0:
      return np.zeros_like(np.asarray(t, dtype=np.float32))
    if arr.size == 1 or self.times.size == 1:
      return np.full_like(np.asarray(t, dtype=np.float32), float(arr[0]))
    return np.interp(t, self.times, arr, left=arr[0], right=arr[-1])


def _normalize(x: np.ndarray) -> np.ndarray:
  """上位パーセンタイルを 1 として 0..1 に正規化する。"""
  if x.size == 0:
    return np.zeros_like(x, dtype=np.float32)
  clean = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
  ref = float(np.percentile(clean, NORM_PERCENTILE))
  if not np.isfinite(ref) or ref <= NORM_EPS:
    return np.zeros_like(clean, dtype=np.float32)
  return np.clip(clean / ref, 0.0, 1.0)


def _subdivide(beats: np.ndarray, n: int) -> np.ndarray:
  """ビート列を n 分割して細かいパルスを作る。"""
  if n <= 1 or beats.size < 2:
    return beats
  out = []
  for a, b in zip(beats[:-1], beats[1:]):
    for k in range(n):
      out.append(a + (b - a) * k / n)
  out.append(beats[-1])
  return np.asarray(out, dtype=np.float64)


def _loadAudio(path: str) -> tuple[np.ndarray, int]:
  """音源をモノラル・解析用サンプリングレートで読み込む。"""
  if not os.path.isfile(path):
    raise AudioError(f"音源が見つかりません: {path}")
  try:
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
  except Exception as e:
    raise AudioError(f"音源を読み込めません: {path} ({e})") from e
  if y.size == 0:
    raise AudioError(f"音源が空です: {path}")
  return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), sr


def _trackBeats(onsetEnv: np.ndarray, sr: int, bpm: float) -> tuple[float, np.ndarray]:
  """ビート時刻を推定し、必要ならテンポ (bpm) に合わせて等間隔化する。"""
  try:
    startBpm = bpm if bpm > 0 else DEFAULT_START_BPM
    tempo, beatFrames = librosa.beat.beat_track(
      onset_envelope=onsetEnv, sr=sr, hop_length=HOP_LENGTH, start_bpm=startBpm,
    )
    tempoVal = float(np.asarray(tempo).reshape(-1)[0]) if np.asarray(tempo).size else startBpm
    if not np.isfinite(tempoVal) or tempoVal <= 0.0:
      tempoVal = startBpm
    beats = librosa.frames_to_time(beatFrames, sr=sr, hop_length=HOP_LENGTH)
    beats = np.unique(beats[np.isfinite(beats)])
  except Exception as e:
    print(f"[warn] ビート検出に失敗したため等間隔フォールバックを使用します ({e})", file=sys.stderr)
    tempoVal = bpm if bpm > 0 else DEFAULT_START_BPM
    beats = np.empty(0, dtype=np.float64)

  if bpm > 0 and beats.size >= 2:
    step = 60.0 / bpm
    t0 = float(beats[0])
    tEnd = float(beats[-1])
    beats = np.arange(t0, tEnd + step * 0.5, step, dtype=np.float64)
    tempoVal = bpm
  elif beats.size == 0:
    step = 60.0 / max(1.0, tempoVal)
    dur = float(onsetEnv.size * HOP_LENGTH) / float(sr)
    beats = np.arange(0.0, max(step, dur), step, dtype=np.float64)
  return tempoVal, beats


def _bandEnergies(y: np.ndarray, sr: int, nFrames: int) -> dict:
  """STFT パワースペクトログラムを帯域ごとに集計し、平滑化・正規化する。"""
  S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)) ** 2
  freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
  window = np.hanning(SMOOTH_TAPS)
  window /= window.sum()

  out = {}
  for name, (lo, hi) in BANDS.items():
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
      out[name] = np.zeros(nFrames, dtype=np.float32)
      continue
    raw = S[mask].mean(axis=0)[:nFrames]
    if raw.size < nFrames:
      raw = np.pad(raw, (0, nFrames - raw.size))
    smoothed = np.convolve(np.sqrt(np.maximum(raw, 0.0)), window, mode="same")
    out[name] = _normalize(smoothed).astype(np.float32)
  return out


def analyze(path: str, bpm: float = 0.0, subdiv: int = 1) -> Analysis:
  """音源ファイルを解析して Analysis を返す。"""
  y, sr = _loadAudio(path)
  duration = float(y.size) / float(sr)
  onsetEnv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
  onsetNorm = _normalize(onsetEnv).astype(np.float32)
  nFrames = onsetNorm.size
  times = librosa.frames_to_time(np.arange(nFrames), sr=sr, hop_length=HOP_LENGTH)
  tempo, beats = _trackBeats(onsetEnv, sr, bpm)
  if subdiv > 1:
    beats = _subdivide(beats, subdiv)
  bands = _bandEnergies(y, sr, nFrames)
  return Analysis(
    sampleRate=sr,
    duration=duration,
    tempo=tempo,
    times=times.astype(np.float64),
    beats=beats.astype(np.float64),
    onset=onsetNorm,
    bands=bands,
  )
