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
    arr = self.onset if name == "onset" else self.bands[name]
    return np.interp(t, self.times, arr, left=arr[0], right=arr[-1])


def _normalize(x: np.ndarray) -> np.ndarray:
  """上位パーセンタイルを 1 として 0..1 に正規化する。"""
  ref = np.percentile(x, NORM_PERCENTILE)
  if ref <= NORM_EPS:
    return np.zeros_like(x)
  return np.clip(x / ref, 0.0, 1.0)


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
  except Exception as e:  # librosa はデコーダごとに異なる例外を投げるためまとめて捕捉する
    raise AudioError(f"音源を読み込めません: {path} ({e})") from e
  if y.size < N_FFT:
    raise AudioError(f"音源が短すぎて解析できません: {path}")
  return y, int(sr)


def _trackBeats(onsetEnv: np.ndarray, sr: int, bpm: float) -> tuple[float, np.ndarray]:
  """オンセット包絡からビート時刻を求める。bpm > 0 ならテンポをその値に固定する。"""
  # start_bpm は推定の初期値にすぎないので、倍テンポ・半テンポ誤検出を防ぐには bpm= で固定する
  tempoArgs = {"bpm": bpm} if bpm > 0 else {"start_bpm": DEFAULT_START_BPM}
  tempo, beatFrames = librosa.beat.beat_track(
    onset_envelope=onsetEnv,
    sr=sr,
    hop_length=HOP_LENGTH,
    trim=False,
    **tempoArgs,
  )
  beats = librosa.frames_to_time(beatFrames, sr=sr, hop_length=HOP_LENGTH)
  return float(np.atleast_1d(tempo)[0]), np.asarray(beats, dtype=np.float64)


def _bandEnergies(y: np.ndarray, sr: int) -> dict:
  """帯域ごとの平均振幅を平滑化・正規化して返す。"""
  spec = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
  freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
  kernel = np.hanning(SMOOTH_TAPS)
  kernel /= kernel.sum()

  bands = {}
  for name, (low, high) in BANDS.items():
    mask = (freqs >= low) & (freqs < high)
    energy = spec[mask].mean(axis=0) if mask.any() else np.zeros(spec.shape[1])
    energy = np.convolve(energy, kernel, mode="same")
    bands[name] = _normalize(energy).astype(np.float32)
  return bands


def analyze(path: str, bpm: float = 0.0, subdiv: int = 1) -> Analysis:
  """音源を解析してビート時刻・オンセット強度・帯域エネルギーをまとめて返す。"""
  y, sr = _loadAudio(path)
  onsetEnv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
  tempo, beats = _trackBeats(onsetEnv, sr, bpm)
  beats = _subdivide(beats, subdiv)
  bands = _bandEnergies(y, sr)
  if beats.size == 0:
    print("[warn] ビートを検出できませんでした。押し出しは発生しません", file=sys.stderr)

  n = min(len(onsetEnv), *(len(v) for v in bands.values()))
  times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=HOP_LENGTH)
  return Analysis(
    sampleRate=sr,
    duration=float(len(y)) / sr,
    tempo=tempo,
    times=times.astype(np.float64),
    beats=beats,
    onset=_normalize(onsetEnv[:n]).astype(np.float32),
    bands={k: v[:n] for k, v in bands.items()},
  )
