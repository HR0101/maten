"""音楽解析 → 線分追跡 → 描画 → 書き出しを 1 フレームずつ回す。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

import cv2
import numpy as np
from tqdm import tqdm

from . import audio as audioModule
from .anim import beatEnvelope, buildInstances
from .errors import EncodeError
from .lines import LineTracker
from .render import Renderer
from .video import VideoSource, detectActiveArea, probeVideo, targetSize

AUDIO_BITRATE = "320k"
FPS_MAX_DENOMINATOR = 1001      # 23.976 などを 24000/1001 の分数で ffmpeg に渡すため
MAX_ERROR_LOG_CHARS = 4000      # 例外メッセージに載せる ffmpeg ログの最大文字数
PREVIEW_WINDOW = "Maten"
PREVIEW_QUIT_KEYS = (27, ord("q"))
PREVIEW_WAIT_MS = 1


def _fpsText(fps: float) -> str:
  """fps を ffmpeg に渡す分数表記にする。"""
  frac = Fraction(fps).limit_denominator(FPS_MAX_DENOMINATOR)
  return f"{frac.numerator}/{frac.denominator}"


def _ffmpegCommand(exe: str, cfg, width: int, height: int, fps: float) -> list[str]:
  """rawvideo (rgb24) を標準入力から受け取り、音源と多重化して mp4 にするコマンド。"""
  return [
    exe, "-y", "-hide_banner", "-loglevel", "error",
    "-f", "rawvideo", "-pix_fmt", "rgb24",
    "-s", f"{width}x{height}", "-r", _fpsText(fps), "-i", "pipe:0",
    "-i", cfg.audio,
    "-map", "0:v:0", "-map", "1:a:0",
    # RGB -> YUV を BT.709 で変換し、そのことをタグにも書く（HD 素材の色ずれ防止）
    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-c:v", "libx264", "-crf", str(cfg.crf), "-preset", cfg.x264Preset,
    "-c:a", "aac", "-b:a", AUDIO_BITRATE,
    "-movflags", "+faststart",
    "-shortest", cfg.out,
  ]


class Encoder:
  """ffmpeg にフレームをパイプで流して mp4 に書き出す。"""

  def __init__(self, cfg, width: int, height: int, fps: float):
    exe = shutil.which("ffmpeg")
    if exe is None:
      raise EncodeError("ffmpeg が PATH にありません（macOS なら brew install ffmpeg で導入できます）")
    outDir = os.path.dirname(os.path.abspath(cfg.out))
    try:
      os.makedirs(outDir, exist_ok=True)
    except OSError as e:
      raise EncodeError(f"出力先フォルダを作れません: {outDir} ({e})") from e
    # stderr をパイプにすると読み出さない限り ffmpeg が詰まり得るので、一時ファイルへ逃がす
    self.errLog = tempfile.TemporaryFile()
    try:
      self.proc = subprocess.Popen(
        _ffmpegCommand(exe, cfg, width, height, fps),
        stdin=subprocess.PIPE, stderr=self.errLog,
      )
    except OSError as e:
      self.errLog.close()
      raise EncodeError(f"ffmpeg を起動できません: {e}") from e

  def _errorText(self) -> str:
    """ffmpeg が出力したエラーログの末尾を返す。"""
    self.errLog.seek(0)
    text = self.errLog.read().decode("utf-8", errors="replace").strip()
    return text[-MAX_ERROR_LOG_CHARS:] or "（ログなし）"

  def write(self, frameRgb: np.ndarray) -> None:
    """1 フレームを書き込む。ffmpeg が落ちていれば原因を添えて EncodeError。"""
    try:
      self.proc.stdin.write(frameRgb.tobytes())
    except (BrokenPipeError, OSError) as e:
      self.proc.wait()
      raise EncodeError(f"ffmpeg が途中で終了しました:\n{self._errorText()}") from e

  def close(self, check: bool = True) -> None:
    """入力を閉じて ffmpeg の終了を待つ。check=True なら失敗を EncodeError にする。"""
    try:
      if self.proc.stdin and not self.proc.stdin.closed:
        self.proc.stdin.close()
    except (BrokenPipeError, OSError):
      pass  # 既に落ちている場合は下の終了コードで判定する
    code = self.proc.wait()
    message = self._errorText() if code != 0 else ""
    self.errLog.close()
    if check and code != 0:
      raise EncodeError(f"ffmpeg が異常終了しました (code={code}):\n{message}")


def _renderFrame(frameBgr, cut: bool, t: float, tracker, renderer, ana, cfg, size) -> np.ndarray:
  """1 フレーム分の線分追跡・インスタンス生成・描画を行う。"""
  rgb = cv2.cvtColor(frameBgr, cv2.COLOR_BGR2RGB)
  gray = cv2.cvtColor(frameBgr, cv2.COLOR_BGR2GRAY)
  tracks = tracker.update(gray, cut=cut)
  extrude, glow = buildInstances(tracks, t, ana, cfg, size, rgb)
  zoom = cfg.zoomAmt * float(beatEnvelope(t - cfg.beatOffset, ana.beats, cfg)[0])
  return renderer.draw(rgb, extrude, glow, zoom=zoom)


def _showPreview(frameRgb: np.ndarray) -> bool:
  """プレビューウィンドウに表示する。終了キーが押されたら False。"""
  cv2.imshow(PREVIEW_WINDOW, cv2.cvtColor(frameRgb, cv2.COLOR_RGB2BGR))
  key = cv2.waitKey(PREVIEW_WAIT_MS) & 0xFF
  return key not in PREVIEW_QUIT_KEYS


def _describeFit(info, audioDuration: float, duration: float, cfg) -> str:
  """映像と音源の尺の合わせ方を説明する 1 行を作る。"""
  if cfg.fitMode == "stretch":
    return f"stretch x{audioDuration / info.duration:.3f}（{info.duration:.1f}s -> {audioDuration:.1f}s）  出力 {duration:.1f}s"
  return f"{cfg.fitMode}（映像 {info.duration:.1f}s）  出力 {duration:.1f}s"


def run(cfg, preview: bool = False) -> None:
  """設定に従ってビジュアライザを実行する（preview=True ならウィンドウ表示のみ）。"""
  cfg.validate()
  ana = audioModule.analyze(cfg.audio, bpm=cfg.bpm, subdiv=cfg.subdiv)
  print(f"[audio] tempo={ana.tempo:.1f} BPM  beats={ana.beats.size}  dur={ana.duration:.1f}s")

  info = probeVideo(cfg.video)
  fps = cfg.fps if cfg.fps > 0 else info.fps
  size = targetSize(info, cfg.width)
  # stretch の伸縮率は常に音源全体の長さで決め、duration は出力を途中で打ち切るためだけに使う
  # （duration を短くして試し書きしても、本番と同じ位置関係の映像になる）
  fitCount = int(round(ana.duration * fps))
  duration = min(cfg.duration, ana.duration) if cfg.duration > 0 else ana.duration
  frameCount = int(round(duration * fps))
  area = detectActiveArea(info, size) if cfg.autoLetterbox else None
  print(f"[video] {info.width}x{info.height}@{info.fps:.3f} -> {size[0]}x{size[1]}@{fps:.3f}  "
        f"{_describeFit(info, ana.duration, duration, cfg)}  frames={frameCount}")
  if area is not None:
    print(f"[video] 黒帯を除いた有効領域: x={area[0]:.0f}..{area[2]:.0f} y={area[1]:.0f}..{area[3]:.0f}")

  source = VideoSource(info, size, fps, fitCount, cfg)
  tracker = LineTracker(cfg, size, activeArea=area)
  renderer = None
  encoder = None
  finished = False
  written = 0
  started = time.time()
  try:
    renderer = Renderer(size[0], size[1], cfg)
    encoder = None if preview else Encoder(cfg, size[0], size[1], fps)
    for i in tqdm(range(frameCount), unit="f", disable=preview):
      frameBgr, cut = source.read()
      if frameBgr is None:
        break
      out = _renderFrame(frameBgr, cut, i / fps, tracker, renderer, ana, cfg, size)
      if preview:
        if not _showPreview(out):
          break
      else:
        encoder.write(out)
      written += 1
    finished = True
  finally:
    source.release()
    if renderer is not None:
      renderer.release()
    if encoder is not None:
      # 例外で抜けた場合も ffmpeg を閉じてファイルを確定させるが、元の例外を優先する
      encoder.close(check=finished)
    if preview:
      cv2.destroyAllWindows()

  if not preview:
    elapsed = time.time() - started
    print(f"[done] {cfg.out}  {written} frames  {elapsed:.0f}s ({written / max(elapsed, 1e-6):.1f} f/s)")
    if written < frameCount:
      print(f"[warn] 映像が先に尽きたため {written}/{frameCount} フレームで終了しました", file=sys.stderr)
