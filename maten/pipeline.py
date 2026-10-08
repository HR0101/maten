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
from .edit import buildEditPlan, describePlan
from .errors import ConfigError, EncodeError
from .lines import LineTracker
from .music import analyzeStructure
from .render import Renderer
from .video import VideoSource, detectActiveArea, probeVideo, resolveClip, scanShots, targetSize

AUDIO_BITRATE = "320k"
FPS_MAX_DENOMINATOR = 1001      # 23.976 などを 24000/1001 の分数で ffmpeg に渡すため
MAX_ERROR_LOG_CHARS = 4000      # 例外メッセージに載せる ffmpeg ログの最大文字数
PREVIEW_WINDOW = "Maten"
PREVIEW_QUIT_KEYS = (27, ord("q"))
PREVIEW_WAIT_MS = 1
CUT_PUNCH_DECAY = 0.35          # カット頭の寄りが落ち着くまでの時定数 (秒)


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
    "-ss", f"{cfg.start:.6f}", "-i", cfg.audio,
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


def _fadeAt(t: float, duration: float, cfg) -> float:
  """冒頭と末尾の黒への溶け込みを 0..1 で返す。"""
  fade = 1.0
  if cfg.fadeIn > 0.0:
    fade = min(fade, t / cfg.fadeIn)
  if cfg.fadeOut > 0.0:
    fade = min(fade, (duration - t) / cfg.fadeOut)
  return float(np.clip(fade, 0.0, 1.0))


def _renderFrame(frameBgr, cut: bool, t: float, tracker, renderer, ana, cfg, size,
                 structure, progress: float, fade: float, sinceCut: float) -> np.ndarray:
  """1 フレーム分の線分追跡・インスタンス生成・描画を行う。"""
  rgb = cv2.cvtColor(frameBgr, cv2.COLOR_BGR2RGB)
  gray = cv2.cvtColor(frameBgr, cv2.COLOR_BGR2GRAY)
  intensity = structure.intensityAt(t)
  accent = structure.accentAt(t)
  flash = structure.flashAt(t)
  tracks = tracker.update(gray, cut=cut)
  faces, lines = buildInstances(tracks, t, ana, cfg, size, rgb,
                                intensity=intensity, accent=accent)
  beat = float(beatEnvelope(t - cfg.beatOffset, ana.beats, cfg)[0])
  # 拍での寄りと、1 カットの間にゆっくり寄るケンバーンズを重ねる
  punch = cfg.cutPunch * float(np.exp(-sinceCut / CUT_PUNCH_DECAY))
  zoom = cfg.zoomAmt * beat * (0.4 + 0.6 * intensity) + cfg.kenBurns * progress + punch
  return renderer.draw(rgb, faces, lines, zoom=zoom, beat=beat,
                       intensity=intensity, time=t, flash=flash, fade=fade)


def _showPreview(frameRgb: np.ndarray) -> bool:
  """プレビューウィンドウに表示する。終了キーが押されたら False。"""
  cv2.imshow(PREVIEW_WINDOW, cv2.cvtColor(frameRgb, cv2.COLOR_RGB2BGR))
  key = cv2.waitKey(PREVIEW_WAIT_MS) & 0xFF
  return key not in PREVIEW_QUIT_KEYS


def _describeFit(info, clip, audioDuration: float, startFrame: int, frameCount: int, fps: float, cfg) -> str:
  """使う映像の範囲、音源への尺の合わせ方、書き出す範囲を説明する 1 行を作る。"""
  clipStart = clip.start / info.fps
  clipLength = clip.count / info.fps
  used = f"映像 {clipStart:.2f}s〜{clipStart + clipLength:.2f}s（{clipLength:.1f}s）"
  span = f"出力 {startFrame / fps:.1f}s〜{(startFrame + frameCount) / fps:.1f}s（{frameCount} フレーム）"
  if cfg.fitMode == "stretch":
    return f"{used} を stretch x{audioDuration / clipLength:.3f} で {audioDuration:.1f}s へ  {span}"
  return f"{used} を {cfg.fitMode}  {span}"


def _outputRange(cfg, audioDuration: float, fps: float) -> tuple[int, int]:
  """書き出す出力フレームの範囲を (開始フレーム, フレーム数) で返す。"""
  totalFrames = int(round(audioDuration * fps))
  startFrame = int(round(cfg.start * fps))
  if startFrame >= totalFrames:
    raise ConfigError(f"start={cfg.start}s が音源の長さ ({audioDuration:.1f}s) を超えています")
  endFrame = totalFrames
  if cfg.duration > 0:
    endFrame = min(totalFrames, startFrame + int(round(cfg.duration * fps)))
  return startFrame, endFrame - startFrame


def run(cfg, preview: bool = False) -> None:
  """設定に従ってビジュアライザを実行する（preview=True ならウィンドウ表示のみ）。"""
  cfg.validate()
  ana = audioModule.analyze(cfg.audio, bpm=cfg.bpm, subdiv=cfg.subdiv)
  structure = analyzeStructure(ana)
  print(f"[audio] tempo={ana.tempo:.1f} BPM  beats={ana.beats.size}  dur={ana.duration:.1f}s")
  print(f"[audio] 小節={structure.bars.size}  盛り上がりの段差={structure.drops.size} 箇所")

  info = probeVideo(cfg.video)
  fps = cfg.fps if cfg.fps > 0 else info.fps
  size = targetSize(info, cfg.width)
  # stretch の伸縮率は常に音源全体の長さで決め、start / duration は書き出す範囲を切り出すためだけに使う
  # （一部だけ試し書きしても、本番と同じ位置関係の映像になる）
  fitCount = int(round(ana.duration * fps))
  startFrame, frameCount = _outputRange(cfg, ana.duration, fps)
  clip = resolveClip(info, cfg.videoStart, cfg.videoEnd, cfg.cutThreshold)
  area = detectActiveArea(info, size, clip) if cfg.autoLetterbox else None
  print(f"[video] {info.width}x{info.height}@{info.fps:.3f} -> {size[0]}x{size[1]}@{fps:.3f}")
  print(f"[video] {_describeFit(info, clip, ana.duration, startFrame, frameCount, fps, cfg)}")
  if area is not None:
    print(f"[video] 黒帯を除いた有効領域: x={area[0]:.0f}..{area[2]:.0f} y={area[1]:.0f}..{area[3]:.0f}")

  plan = None
  if cfg.fitMode == "edit":
    shots = scanShots(info, clip, cfg.cutThreshold)
    plan = buildEditPlan(structure, shots, fps, startFrame + frameCount)
    print(f"[edit] ショット {len(shots)} 本  {describePlan(plan, fps)}")
  source = VideoSource(info, clip, size, fps, fitCount, cfg, plan=plan)
  tracker = LineTracker(cfg, size, activeArea=area)
  renderer = None
  encoder = None
  finished = False
  written = 0
  lastCut = startFrame / fps
  started = time.time()
  try:
    source.seekOutput(startFrame)
    renderer = Renderer(size[0], size[1], cfg)
    encoder = None if preview else Encoder(cfg, size[0], size[1], fps)
    for i in tqdm(range(frameCount), unit="f", disable=preview):
      frameBgr, cut = source.read()
      if frameBgr is None:
        break
      t = (startFrame + i) / fps
      if cut:
        lastCut = t
      out = _renderFrame(frameBgr, cut, t, tracker, renderer, ana, cfg, size,
                         structure, source.progress, _fadeAt(t, ana.duration, cfg), t - lastCut)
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
