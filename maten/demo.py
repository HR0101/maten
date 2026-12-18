"""maten.demo — 外部素材なしで動作確認できる夜景摩天楼＋128 BPM ビート音源ジェネレータ。"""

from __future__ import annotations

import os
import wave
from pathlib import Path

import cv2
import numpy as np

from .errors import MatenError


def _writeDemoVideo(
  videoPath: str,
  durationSec: float,
  width: int,
  height: int,
  fps: int,
) -> None:
  totalFrames = max(2, int(round(durationSec * fps)))
  fourcc = cv2.VideoWriter_fourcc(*"mp4v")
  writer = cv2.VideoWriter(videoPath, fourcc, float(fps), (width, height))
  if not writer.isOpened():
    raise MatenError(f"デモ用動画ファイルを作成できませんでした: {videoPath}")

  try:
    yGrad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    skyB = np.clip((38.0 - 24.0 * yGrad), 8.0, 48.0).astype(np.uint8)
    skyG = np.clip((18.0 - 10.0 * yGrad), 4.0, 28.0).astype(np.uint8)
    skyR = np.clip((14.0 - 6.0 * yGrad), 4.0, 22.0).astype(np.uint8)
    skyTemplate = np.empty((height, width, 3), dtype=np.uint8)
    skyTemplate[:, :, 0] = skyB
    skyTemplate[:, :, 1] = skyG
    skyTemplate[:, :, 2] = skyR

    rng = np.random.default_rng(42)

    buildingsFar = []
    x = -80
    while x < width + 180:
      bw = int(rng.integers(max(40, width // 18), max(80, width // 10)))
      bh = int(rng.integers(int(height * 0.25), int(height * 0.62)))
      col = (int(rng.integers(24, 38)), int(rng.integers(26, 40)), int(rng.integers(32, 48)))
      buildingsFar.append((x, bw, bh, col))
      x += bw + int(rng.integers(6, 20))

    buildingsNear = []
    x = -120
    while x < width + 240:
      bw = int(rng.integers(max(56, width // 14), max(110, width // 7)))
      bh = int(rng.integers(int(height * 0.34), int(height * 0.78)))
      col = (int(rng.integers(40, 62)), int(rng.integers(44, 68)), int(rng.integers(52, 78)))
      winCol = (
        (165, 225, 255) if rng.random() > 0.3 else (255, 215, 160)
      )
      buildingsNear.append((x, bw, bh, col, winCol, rng.random() > 0.45))
      x += bw + int(rng.integers(10, 28))

    for fIdx in range(totalFrames):
      frame = skyTemplate.copy()
      prog = fIdx / max(1, totalFrames - 1)
      shiftFar = int(round(prog * width * 0.08))
      shiftNear = int(round(prog * width * 0.18))

      for bx, bw, bh, col in buildingsFar:
        x0 = bx - shiftFar
        x1 = x0 + bw
        if x1 <= 0 or x0 >= width:
          continue
        y0 = height - bh
        cv2.rectangle(frame, (max(0, x0), y0), (min(width - 1, x1), height - 1), col, -1)
        cv2.line(frame, (max(0, x0), y0), (min(width - 1, x1), y0), (80, 95, 115), 1)

      for bx, bw, bh, col, winCol, hasRoofLight in buildingsNear:
        x0 = bx - shiftNear
        x1 = x0 + bw
        if x1 <= 0 or x0 >= width:
          continue
        cx0 = max(0, x0)
        cx1 = min(width - 1, x1)
        y0 = height - bh
        cv2.rectangle(frame, (cx0, y0), (cx1, height - 1), col, -1)
        cv2.rectangle(frame, (cx0, y0), (cx1, height - 1), (125, 140, 165), 1)

        stepY = max(12, height // 40)
        stepX = max(10, width // 80)
        for wy in range(y0 + 10, height - 12, stepY):
          for wx in range(x0 + 8, x1 - 8, stepX):
            if 0 <= wx < width - 4 and ((wx + wy * 3) % 7 != 0):
              cv2.rectangle(frame, (wx, wy), (wx + 4, wy + 6), winCol, -1)

        if hasRoofLight and 4 <= (x0 + bw // 2) < width - 4:
          midX = x0 + bw // 2
          cv2.line(frame, (midX, y0), (midX, max(0, y0 - 24)), (160, 175, 195), 2)
          if (fIdx // 8) % 2 == 0:
            cv2.circle(frame, (midX, max(2, y0 - 24)), 3, (90, 90, 255), -1)

      writer.write(frame)
  finally:
    writer.release()


def _writeDemoAudio(audioPath: str, durationSec: float, sr: int = 44100, bpm: float = 128.0) -> None:
  nSamples = max(sr, int(round(durationSec * sr)))
  t = np.arange(nSamples, dtype=np.float64) / float(sr)
  beatPeriod = 60.0 / bpm
  phaseInBeat = np.mod(t, beatPeriod)
  beatIndex = np.floor(t / beatPeriod).astype(np.int64)

  kickEnv = np.exp(-phaseInBeat * 18.0)
  kickFreq = 48.0 + 110.0 * np.exp(-phaseInBeat * 35.0)
  kick = np.sin(2.0 * np.pi * kickFreq * phaseInBeat) * kickEnv * 0.72

  sub = np.sin(2.0 * np.pi * 55.0 * t) * 0.22

  isClapBeat = (beatIndex % 2) == 1
  clapEnv = np.where(isClapBeat, np.exp(-phaseInBeat * 24.0), 0.0)
  rng = np.random.default_rng(128)
  noise = rng.standard_normal(nSamples)
  clap = noise * clapEnv * 0.35

  eighthPeriod = beatPeriod * 0.5
  phaseEighth = np.mod(t, eighthPeriod)
  hatEnv = np.exp(-phaseEighth * 65.0)
  hat = (noise - np.roll(noise, 1)) * 0.5 * hatEnv * 0.18

  mix = np.tanh((kick + sub + clap + hat) * 0.95)
  pcm = np.clip(np.round(mix * 32767.0), -32768, 32767).astype("<i2")

  with wave.open(audioPath, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(pcm.tobytes())


def generateDemoAssets(
  outDir: str,
  durationSec: float = 6.0,
  width: int = 1280,
  height: int = 720,
  fps: int = 30,
) -> tuple[str, str]:
  """指定ディレクトリにデモ用の夜景摩天楼 MP4 と 128 BPM WAV を生成してパスを返す。"""
  os.makedirs(outDir, exist_ok=True)
  w = max(2, int(width) & ~1)
  h = max(2, int(height) & ~1)
  dur = max(1.0, float(durationSec))
  safeFps = max(1, int(fps))

  videoPath = str(Path(outDir) / "demo_skyline.mp4")
  audioPath = str(Path(outDir) / "demo_beat_128bpm.wav")

  _writeDemoVideo(videoPath, dur, w, h, safeFps)
  _writeDemoAudio(audioPath, dur)
  return videoPath, audioPath
