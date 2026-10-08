"""コマンドライン入口: python -m maten --video a.mp4 --audio a.wav"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import fields

from .config import ENUM_CHOICES, Config
from .errors import MatenError
from .pipeline import run

TRUE_WORDS = ("1", "true", "yes", "on")
FALSE_WORDS = ("0", "false", "no", "off")
TIME_FIELDS = ("start", "duration", "videoStart", "videoEnd")  # 分:秒 表記も受け付けるフィールド
SECONDS_PER_UNIT = 60
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INTERRUPTED = 130


def _flagName(fieldName: str) -> str:
  """camelCase のフィールド名を --kebab-case のオプション名にする（例: maxExtRel -> --max-ext-rel）。"""
  return "--" + re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", fieldName).lower()


def _parseBool(text: str) -> bool:
  """true/false 系の文字列を bool にする。"""
  word = text.strip().lower()
  if word in TRUE_WORDS:
    return True
  if word in FALSE_WORDS:
    return False
  raise argparse.ArgumentTypeError(f"真偽値として解釈できません: {text}（true / false を指定）")


def _parseSeconds(text: str) -> float:
  """「秒」「分:秒」「時:分:秒」の文字列を秒数にする（例: 4:14 -> 254.0）。"""
  try:
    seconds = 0.0
    for part in text.strip().split(":"):
      seconds = seconds * SECONDS_PER_UNIT + float(part)
  except ValueError as e:
    raise argparse.ArgumentTypeError(f"時刻として解釈できません: {text}（例: 254 / 4:14）") from e
  return seconds


def buildParser() -> argparse.ArgumentParser:
  """Config の全フィールドをオプションとして持つパーサを作る。"""
  p = argparse.ArgumentParser(
    prog="maten",
    description="Maten（摩天）: 空撮映像のビルの辺をビートに合わせて押し出すビジュアライザ",
  )
  p.add_argument("--preset", dest="presetPath", metavar="JSON", help="JSON プリセットを読み込む")
  p.add_argument("--save-preset", dest="savePresetPath", metavar="JSON",
                 help="実行せずに現在の設定を JSON 保存する")
  p.add_argument("--preview", action="store_true", help="書き出さずウィンドウでプレビューする（q / Esc で終了）")

  for f in fields(Config):
    kwargs = {"dest": f.name, "default": None, "help": f"既定値: {f.default}"}
    if isinstance(f.default, bool):
      kwargs.update(type=_parseBool, metavar="BOOL")
    elif f.name in TIME_FIELDS:
      kwargs.update(type=_parseSeconds, metavar="SEC|M:SS")
    elif f.name in ENUM_CHOICES:
      # 列挙型は metavar を付けず、ヘルプに選択肢をそのまま出す
      kwargs.update(type=str, choices=ENUM_CHOICES[f.name])
    else:
      kwargs.update(type=type(f.default), metavar=type(f.default).__name__.upper())
    p.add_argument(_flagName(f.name), **kwargs)
  return p


def _buildConfig(args: argparse.Namespace) -> Config:
  """プリセット → コマンドライン指定の順に重ねて設定を作る。"""
  cfg = Config.load(args.presetPath) if args.presetPath else Config()
  overrides = {f.name: getattr(args, f.name) for f in fields(Config)
               if getattr(args, f.name) is not None}
  cfg.update(overrides, source="コマンドライン")
  cfg.validate()
  return cfg


def main(argv: list[str] | None = None) -> int:
  args = buildParser().parse_args(argv)
  try:
    cfg = _buildConfig(args)
    if args.savePresetPath:
      cfg.save(args.savePresetPath)
      print(f"[saved] {args.savePresetPath}")
      return EXIT_OK
    if not cfg.video or not cfg.audio:
      print("[error] --video と --audio は必須です", file=sys.stderr)
      return EXIT_ERROR
    run(cfg, preview=args.preview)
  except MatenError as e:
    print(f"[error] {e}", file=sys.stderr)
    return EXIT_ERROR
  except KeyboardInterrupt:
    print("\n[中断] 停止しました（書き出し中だった場合は、そこまでの動画を確定済みです）", file=sys.stderr)
    return EXIT_INTERRUPTED
  return EXIT_OK


if __name__ == "__main__":
  sys.exit(main())
