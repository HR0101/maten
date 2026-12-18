"""コマンドライン入口: python -m maten --video a.mp4 --audio a.wav"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from dataclasses import fields

from .config import BUILTIN_STYLES, ENUM_CHOICES, STYLE_DESCRIPTIONS, Config, _readJson
from .demo import generateDemoAssets
from .errors import MatenError
from .pipeline import run

TRUE_WORDS = ("1", "true", "yes", "on")
FALSE_WORDS = ("0", "false", "no", "off")
TIME_FIELDS = ("start", "duration", "videoStart", "videoEnd")
SECONDS_PER_UNIT = 60
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INTERRUPTED = 130

MAJOR_FIELDS = frozenset({
  "video", "audio", "out", "fps", "width", "start", "duration",
  "fitMode", "bpm", "subdiv", "envShape", "maxExtRel", "lineAlpha", "hue",
})

GROUP_MAP = {
  "io": {"video", "audio", "out", "fps", "width", "start", "duration", "videoStart",
         "videoEnd", "fitMode", "stretchBlend", "cutThreshold", "autoLetterbox", "crf", "x264Preset"},
  "music": {"bpm", "subdiv", "beatOffset", "energyBand", "energyFloor"},
  "detect": {"procScale", "detectEvery", "minLenRel", "maxTracks", "matchDist", "matchAngle",
             "trackDecay", "trackGain", "minScore", "dropAfter", "angleReject", "minEdgeStrength",
             "cannyLow", "cannyHigh", "minContrast", "minEndOpen", "minSourceDetail"},
  "anim": {"envShape", "attack", "decay", "curve", "stagger", "extendMode", "extAspect",
           "maxExtRel", "extJitter", "minEdgeRel", "minFaceRel", "topRatio", "stretchDepth",
           "smearInset", "tipFade", "faceFeather", "outlineWidth", "outlineGain", "avoidOverlap",
           "maxOverlap", "faceMinWidth", "bandLengthRatio", "faceMaxRel", "faceMaxHeightRel",
           "accentExt", "maxInstances"},
}


def _flagName(fieldName: str) -> str:
  return "--" + re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", fieldName).lower()


def _parseBool(text: str) -> bool:
  word = text.strip().lower()
  if word in TRUE_WORDS:
    return True
  if word in FALSE_WORDS:
    return False
  raise argparse.ArgumentTypeError(f"真偽値として解釈できません: {text}（true / false を指定）")


def _parseSeconds(text: str) -> float:
  try:
    seconds = 0.0
    for part in text.strip().split(":"):
      seconds = seconds * SECONDS_PER_UNIT + float(part)
  except ValueError as e:
    raise argparse.ArgumentTypeError(f"時刻として解釈できません: {text}（例: 254 / 4:14）") from e
  return seconds


def buildParser(showAll: bool = False) -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    prog="maten",
    description="Maten（摩天）: 空撮映像のビルの側面をビートに合わせて丁寧に押し出すビジュアライザ",
    epilog="ヒント: 全80以上の詳細パラメータを表示するには --help-all を指定してください。" if not showAll else None,
  )

  gMode = p.add_argument_group("実行モード / デモ / スタイル")
  gMode.add_argument("--demo", action="store_true", help="外部素材なしで夜景摩天楼＋128BPM音源を生成して実行する")
  gMode.add_argument("--careful", action="store_true",
                     help="処理時間より精度を優先し、原寸・毎フレーム精密追跡・高画質設定で実行する")
  gMode.add_argument("--style", choices=tuple(BUILTIN_STYLES.keys()), default=None,
                     help="組み込みスタイルを適用する")
  gMode.add_argument("--list-styles", dest="listStyles", action="store_true",
                     help="組み込みスタイル一覧と設定差分を表示して終了する")
  gMode.add_argument("--preset", dest="presetPath", metavar="JSON", default=None,
                     help="JSON プリセットを読み込む")
  gMode.add_argument("--save-preset", dest="savePresetPath", metavar="JSON", default=None,
                     help="実行せずに現在の設定を JSON 保存する")
  gMode.add_argument("--preview", action="store_true",
                     help="書き出さずウィンドウでプレビューする（q / Esc で終了）")
  gMode.add_argument("--no-audio", dest="noAudio", action="store_true",
                     help="--preview 時に音声を再生しない")
  gMode.add_argument("--help-all", dest="helpAll", action="store_true",
                     help="全オプションの詳細ヘルプを表示して終了する")

  groups = {
    "io": p.add_argument_group("入出力・尺合わせ"),
    "music": p.add_argument_group("音楽解析"),
    "detect": p.add_argument_group("線分検出・追跡"),
    "anim": p.add_argument_group("アニメーション・面の押し出し"),
    "finish": p.add_argument_group("見た目・仕上げ"),
  }

  for f in fields(Config):
    groupKey = "finish"
    for k, names in GROUP_MAP.items():
      if f.name in names:
        groupKey = k
        break

    isVisible = showAll or (f.name in MAJOR_FIELDS)
    helpText = f"既定値: {f.default}" if isVisible else argparse.SUPPRESS

    kwargs: dict = {"dest": f.name, "default": argparse.SUPPRESS, "help": helpText}
    if isinstance(f.default, bool):
      kwargs.update(type=_parseBool, metavar="BOOL")
    elif f.name in TIME_FIELDS:
      kwargs.update(type=_parseSeconds, metavar="SEC|M:SS")
    elif f.name in ENUM_CHOICES:
      kwargs.update(type=str, choices=ENUM_CHOICES[f.name])
    else:
      kwargs.update(type=type(f.default), metavar=type(f.default).__name__.upper())
    groups[groupKey].add_argument(_flagName(f.name), **kwargs)

  return p


def _buildConfig(args: argparse.Namespace) -> Config:
  """優先順位: Config既定値 < --style < --careful < --preset < 明示指定されたCLIフラグ"""
  cfg = Config()
  if getattr(args, "style", None):
    cfg.applyStyle(args.style)
  if getattr(args, "careful", False):
    cfg.applyStyle("careful")
  if getattr(args, "presetPath", None):
    cfg.update(_readJson(args.presetPath), source=args.presetPath)
  argDict = vars(args)
  overrides = {f.name: argDict[f.name] for f in fields(Config) if f.name in argDict}
  if overrides:
    cfg.update(overrides, source="コマンドライン")
  cfg.validate()
  return cfg


def _printStyles() -> None:
  print("利用可能な組み込みスタイル (--style):")
  for name, desc in STYLE_DESCRIPTIONS.items():
    diff = BUILTIN_STYLES.get(name, {})
    diffText = ", ".join(f"{k}={v}" for k, v in diff.items()) if diff else "(既定値そのまま)"
    print(f"  - {name:<10} : {desc}")
    print(f"               差分: {diffText}")


def main(argv: list[str] | None = None) -> int:
  if argv is None:
    argv = sys.argv[1:]
  if "--help-all" in argv:
    buildParser(showAll=True).print_help()
    return EXIT_OK

  args = buildParser(showAll=False).parse_args(argv)
  if getattr(args, "helpAll", False):
    buildParser(showAll=True).print_help()
    return EXIT_OK
  if getattr(args, "listStyles", False):
    _printStyles()
    return EXIT_OK

  try:
    cfg = _buildConfig(args)
    if args.savePresetPath:
      cfg.save(args.savePresetPath)
      print(f"[saved] {args.savePresetPath}")
      return EXIT_OK

    if getattr(args, "demo", False):
      with tempfile.TemporaryDirectory(prefix="maten_demo_") as tmpDir:
        print("[demo] プロシージャル摩天楼映像＋128 BPM ビート音源を生成しています...")
        demoDur = cfg.duration if cfg.duration > 0 else 6.0
        demoW = cfg.width if cfg.width > 0 else 1280
        demoH = max(2, int(round(demoW * 9 / 16)) & ~1)
        videoPath, audioPath = generateDemoAssets(
          tmpDir, durationSec=demoDur, width=demoW, height=demoH,
          fps=int(cfg.fps) if cfg.fps > 0 else 30,
        )
        cfg.video = videoPath
        cfg.audio = audioPath
        run(cfg, preview=args.preview, useAudio=not args.noAudio)
      return EXIT_OK

    if not cfg.video or not cfg.audio:
      print("[error] --video と --audio は必須です（外部素材なしで試すには --demo を指定してください）", file=sys.stderr)
      return EXIT_ERROR
    run(cfg, preview=args.preview, useAudio=not args.noAudio)
  except MatenError as e:
    print(f"[error] {e}", file=sys.stderr)
    return EXIT_ERROR
  except KeyboardInterrupt:
    print("\n[中断] 停止しました（書き出し中だった場合は、そこまでの動画を確定済みです）", file=sys.stderr)
    return EXIT_INTERRUPTED
  return EXIT_OK


if __name__ == "__main__":
  sys.exit(main())
