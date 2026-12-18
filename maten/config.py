"""Maten の全パラメータを 1 つの dataclass にまとめ、スタイル・JSON プリセットとして読み書きする。"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .errors import ConfigError

MAX_PRESET_BYTES = 1024 * 1024  # 1 MiB

# 列挙型パラメータの許容値
ENUM_CHOICES = {
  "fitMode": ("edit", "stretch", "loop", "none"),
  "x264Preset": (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
  ),
  "envShape": ("spike", "hold", "saw"),
  "energyBand": ("low", "mid", "high", "onset"),
  "extendMode": ("forward", "both", "up", "out"),
  "colorMode": ("palette", "frame"),
  "blendMode": ("lighten", "cover"),
}

# 数値パラメータの許容範囲 (下限, 上限)。None はその側に制限なし
RANGE_RULES = {
  "fps": (0.0, 240.0),
  "width": (0, 7680),
  "start": (0.0, None),
  "videoStart": (0.0, None),
  "videoEnd": (0.0, None),
  "duration": (0.0, None),
  "cutThreshold": (0.0, 1.0),
  "crf": (0, 51),
  "bpm": (0.0, 400.0),
  "subdiv": (1, 16),
  "procScale": (0.15, 1.0),
  "detectEvery": (1, 60),
  "minLenRel": (0.0, 1.0),
  "maxTracks": (1, 50000),
  "matchDist": (0.0, None),
  "matchAngle": (0.0, math.pi),
  "trackDecay": (0.0, 1.0),
  "trackGain": (0.0, 1.0),
  "minScore": (0.0, 1.0),
  "dropAfter": (1, 1000),
  "angleReject": (0.0, math.pi),
  "minContrast": (0.0, 1.0),
  "minEdgeStrength": (0.0, None),
  "cannyLow": (0.0, 1000.0),
  "cannyHigh": (0.0, 1000.0),
  "minEndOpen": (0.0, 1.0),
  "minSourceDetail": (0.0, None),
  "attack": (0.0, 10.0),
  "decay": (0.0, 10.0),
  "curve": (0.0, 10.0),
  "stagger": (0.0, 5.0),
  "energyFloor": (0.0, 1.0),
  "maxExtRel": (0.0, 5.0),
  "extAspect": (0.0, 20.0),
  "extJitter": (0.0, 1.0),
  "minEdgeRel": (0.0, 1.0),
  "minFaceRel": (0.0, 1.0),
  "topRatio": (0.0, 1.0),
  "stretchDepth": (0.0, None),
  "smearInset": (0.0, None),
  "tipFade": (0.0, 1.0),
  "faceFeather": (0.0, None),
  "outlineWidth": (0.0, None),
  "outlineGain": (0.0, None),
  "maxOverlap": (0.0, 1.0),
  "faceMinWidth": (1.0, None),
  "bandLengthRatio": (0.0, None),
  "faceMaxRel": (0.0, None),
  "faceMaxHeightRel": (0.0, 1.0),
  "lineWidth": (0.0, None),
  "lineAlpha": (0.0, 1.0),
  "baseAlpha": (0.0, 1.0),
  "hue": (0.0, 1.0),
  "hueSpread": (0.0, 1.0),
  "saturation": (0.0, 1.0),
  "smear": (0.0, 1.0),
  "smearBoost": (0.0, None),
  "cover": (0.0, 1.0),
  "baseGain": (0.0, None),
  "lineGain": (0.0, None),
  "glowGain": (0.0, None),
  "glowSpread": (0.0, None),
  "glowDiv": (1, 32),
  "vignette": (0.0, 1.0),
  "contrast": (0.0, None),
  "gradeSaturation": (0.0, None),
  "coolShadows": (0.0, 1.0),
  "warmHighlights": (0.0, 1.0),
  "grain": (0.0, 1.0),
  "aberration": (0.0, None),
  "exposurePump": (0.0, 1.0),
  "dynamicRange": (0.0, 1.0),
  "sharpen": (0.0, None),
  "fadeIn": (0.0, None),
  "fadeOut": (0.0, None),
  "kenBurns": (0.0, 1.0),
  "cutPunch": (0.0, 1.0),
  "flashAmount": (0.0, 2.0),
  "accentExt": (0.0, None),
  "zoomAmt": (0.0, None),
  "maxInstances": (1, 1000000),
}

STYLE_DESCRIPTIONS: dict[str, str] = {
  "default": "標準設定（バランスの取れた建築ライン＋面の押し出し）",
  "careful": "高精細・毎フレーム精密追跡（原寸検出・毎フレーム更新・高画質書き出し）",
  "neon": "鮮やかシアン・マゼンタ系（グロー・色収差・ライン発光強め）",
  "minimal": "控えめ・細め・洗練（細いライン・低グロー・微小モーション）",
  "kinetic": "激しい8分ビート（大きい押し出し・強い閃光・ズーム）",
  "monochrome": "低彩度・建築白ライン系（モノトーン・高コントラスト）",
}

BUILTIN_STYLES: dict[str, dict[str, Any]] = {
  "default": {},
  "careful": {
    "procScale": 1.0,
    "detectEvery": 1,
    "maxTracks": 1200,
    "trackDecay": 0.92,
    "trackGain": 0.30,
    "stretchBlend": True,
    "avoidOverlap": True,
    "stretchDepth": 24.0,
    "outlineWidth": 1.8,
    "outlineGain": 1.85,
    "faceFeather": 1.0,
    "crf": 14,
    "x264Preset": "slow",
  },
  "neon": {
    "hue": 0.53,
    "hueSpread": 0.35,
    "saturation": 0.95,
    "colorMode": "palette",
    "lineWidth": 2.6,
    "lineAlpha": 0.65,
    "baseAlpha": 0.25,
    "glowGain": 1.25,
    "glowSpread": 3.0,
    "aberration": 1.4,
    "contrast": 1.18,
    "gradeSaturation": 1.28,
  },
  "minimal": {
    "lineWidth": 1.2,
    "lineAlpha": 0.35,
    "glowGain": 0.2,
    "glowSpread": 1.2,
    "maxExtRel": 0.20,
    "extJitter": 0.08,
    "flashAmount": 0.15,
    "zoomAmt": 0.004,
    "grain": 0.015,
    "aberration": 0.2,
    "smear": 0.4,
    "vignette": 0.20,
    "saturation": 0.45,
  },
  "kinetic": {
    "subdiv": 2,
    "envShape": "spike",
    "attack": 0.010,
    "decay": 0.18,
    "maxExtRel": 0.55,
    "accentExt": 2.2,
    "flashAmount": 0.80,
    "cutPunch": 0.045,
    "zoomAmt": 0.025,
    "exposurePump": 0.22,
    "smearBoost": 1.8,
  },
  "monochrome": {
    "colorMode": "palette",
    "saturation": 0.0,
    "gradeSaturation": 0.12,
    "coolShadows": 0.08,
    "warmHighlights": 0.0,
    "contrast": 1.22,
    "lineWidth": 1.6,
    "lineAlpha": 0.45,
    "glowGain": 0.35,
    "outlineWidth": 1.2,
    "grain": 0.040,
  },
}


@dataclass
class Config:
  # --- 入出力 ---
  video: str = ""
  audio: str = ""
  out: str = "out.mp4"
  fps: float = 0.0            # 0 なら入力動画の fps を使う
  width: int = 0              # 0 なら原寸
  start: float = 0.0          # 書き出しを始める位置（音源の秒）
  duration: float = 0.0       # 書き出す長さ (秒)。0 なら start から音源の終わりまで
  videoStart: float = 0.0     # 素材動画のうち使い始める位置 (秒)
  videoEnd: float = 0.0       # 素材動画のうち使い終わる位置 (秒)。0 なら動画の終わりまで
  fitMode: str = "edit"       # edit | stretch | loop | none
  stretchBlend: bool = True   # stretch 時に隣接フレームをクロスフェードして滑らかにする
  cutThreshold: float = 0.03  # シーンチェンジ判定の閾値（0 で無効）
  autoLetterbox: bool = True  # 上下左右の黒帯を自動検出し、その境界を線として拾わない
  crf: int = 16
  x264Preset: str = "slow"

  # --- 音楽解析 ---
  bpm: float = 0.0            # 0 なら自動推定。指定するとテンポを固定する
  subdiv: int = 1             # 1=4分, 2=8分, 4=16分 でパルスを刻む
  beatOffset: float = 0.0     # 手動の同期補正 (秒)。正で映像側が遅れる

  # --- 線分検出 ---
  procScale: float = 0.65
  detectEvery: int = 1
  minLenRel: float = 0.030
  maxTracks: int = 600
  matchDist: float = 14.0
  matchAngle: float = 0.22
  trackDecay: float = 0.90
  trackGain: float = 0.35
  minScore: float = 0.35
  dropAfter: int = 6
  angleReject: float = 0.0
  minEdgeStrength: float = 18.0
  cannyLow: float = 80.0
  cannyHigh: float = 200.0
  minContrast: float = 0.10
  minEndOpen: float = 0.20
  minSourceDetail: float = 10.0

  # --- アニメーション ---
  envShape: str = "spike"
  attack: float = 0.015
  decay: float = 0.26
  curve: float = 1.6
  stagger: float = 0.10
  energyFloor: float = 0.45
  energyBand: str = "low"

  extendMode: str = "both"
  extAspect: float = 1.0
  maxExtRel: float = 0.35
  extJitter: float = 0.25
  minEdgeRel: float = 0.04
  minFaceRel: float = 0.0

  # --- ビルの面の押し出し ---
  topRatio: float = 1.0
  stretchDepth: float = 0.0
  smearInset: float = 6.0
  tipFade: float = 0.15
  faceFeather: float = 0.8
  outlineWidth: float = 1.5
  outlineGain: float = 1.7
  avoidOverlap: bool = True
  maxOverlap: float = 0.1
  faceMinWidth: float = 28.0
  bandLengthRatio: float = 1.0
  faceMaxRel: float = 0.8
  faceMaxHeightRel: float = 0.26

  # --- 見た目 ---
  lineWidth: float = 2.2
  lineAlpha: float = 0.0
  baseAlpha: float = 0.0
  hue: float = 0.52
  hueSpread: float = 0.16
  saturation: float = 0.65
  colorMode: str = "palette"

  smear: float = 1.0
  smearBoost: float = 1.45
  blendMode: str = "lighten"
  cover: float = 1.0

  baseGain: float = 0.95
  lineGain: float = 1.0
  glowGain: float = 0.6
  glowSpread: float = 2.0
  glowDiv: int = 4
  vignette: float = 0.35

  # --- 仕上げ（グレーディング）---
  contrast: float = 1.10
  gradeSaturation: float = 1.12
  coolShadows: float = 0.05
  warmHighlights: float = 0.04
  grain: float = 0.030
  aberration: float = 0.8
  exposurePump: float = 0.10
  dynamicRange: float = 0.40
  sharpen: float = 0.25
  fadeIn: float = 1.5
  fadeOut: float = 3.0
  kenBurns: float = 0.05
  cutPunch: float = 0.020
  flashAmount: float = 0.45
  accentExt: float = 1.6
  zoomAmt: float = 0.012

  maxInstances: int = 40000

  def toDict(self) -> dict[str, Any]:
    return asdict(self)

  @staticmethod
  def load(path: str) -> "Config":
    """JSON プリセットを読み込んで Config を作る。"""
    cfg = Config()
    cfg.update(_readJson(path), source=path)
    cfg.validate()
    return cfg

  def applyStyle(self, name: str) -> "Config":
    """組み込みスタイルを適用する。未知のスタイル名なら ConfigError。"""
    if name not in BUILTIN_STYLES:
      available = ", ".join(BUILTIN_STYLES.keys())
      raise ConfigError(f"未知のスタイル名 '{name}' です（利用可能: {available}）")
    self.update(BUILTIN_STYLES[name], source=f"style:{name}")
    return self

  def update(self, values: dict, source: str = "") -> None:
    """辞書の値で設定を上書きする。未知のキーは警告して無視する。"""
    defaults = {f.name: f.default for f in fields(self)}
    for key, value in values.items():
      if key not in defaults:
        where = f" ({source})" if source else ""
        _warn(f"未知のパラメータを無視します: {key}{where}")
        continue
      setattr(self, key, _coerce(key, value, defaults[key]))

  def validate(self) -> None:
    """有限性・型・列挙値・数値範囲を検査し、問題があればまとめて ConfigError を送出する。"""
    problems = _finiteProblems(self) + _enumProblems(self) + _rangeProblems(self) + _orderProblems(self)
    if problems:
      raise ConfigError("設定値が不正です:\n  - " + "\n  - ".join(problems))

  def save(self, path: str) -> None:
    """現在の設定を JSON プリセットとして保存する。"""
    self.validate()
    try:
      p = Path(path)
      p.parent.mkdir(parents=True, exist_ok=True)
      with open(p, "w", encoding="utf-8") as f:
        json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        f.write("\n")
    except OSError as e:
      raise ConfigError(f"プリセットを保存できません: {path} ({e})") from e


def _warn(message: str) -> None:
  print(f"[warn] {message}", file=sys.stderr)


def _rejectJsonConstant(constant: str) -> Any:
  raise ConfigError(f"JSON 内の不正な定数は許可されていません: {constant}")


def _readJson(path: str) -> dict:
  p = Path(path)
  try:
    if not p.is_file():
      raise ConfigError(f"プリセットが見つかりません: {path}")
    size = p.stat().st_size
    if size > MAX_PRESET_BYTES:
      raise ConfigError(f"プリセットのサイズが上限 ({MAX_PRESET_BYTES} bytes) を超えています: {path}")
    with open(p, "r", encoding="utf-8") as f:
      data = json.load(f, parse_constant=_rejectJsonConstant)
  except ConfigError:
    raise
  except FileNotFoundError as e:
    raise ConfigError(f"プリセットが見つかりません: {path}") from e
  except json.JSONDecodeError as e:
    raise ConfigError(f"プリセットの JSON が壊れています: {path}（{e.lineno} 行目: {e.msg}）") from e
  except OSError as e:
    raise ConfigError(f"プリセットを読み込めません: {path} ({e})") from e
  if not isinstance(data, dict):
    raise ConfigError(f"プリセットの最上位は JSON オブジェクトである必要があります: {path}")
  return data


def _coerce(key: str, value, default):
  if isinstance(default, bool):
    if isinstance(value, bool):
      return value
  elif isinstance(default, int):
    if isinstance(value, int) and not isinstance(value, bool):
      return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
      return int(value)
  elif isinstance(default, float):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
      val = float(value)
      if not math.isfinite(val):
        raise ConfigError(f"{key} に NaN/Inf は指定できません")
      return val
  elif isinstance(default, str):
    if isinstance(value, str):
      return value
  expected = type(default).__name__
  raise ConfigError(f"{key} の型が不正です: {value!r}（期待する型: {expected}）")


def _finiteProblems(cfg: Config) -> list[str]:
  problems = []
  for f in fields(cfg):
    if isinstance(f.default, float):
      val = getattr(cfg, f.name)
      if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        problems.append(f"{f.name}={val!r} は有限の数値にしてください")
  return problems


def _enumProblems(cfg: Config) -> list[str]:
  problems = []
  for name, choices in ENUM_CHOICES.items():
    value = getattr(cfg, name)
    if value not in choices:
      problems.append(f"{name}={value!r} は {' | '.join(choices)} のいずれかにしてください")
  return problems


def _rangeProblems(cfg: Config) -> list[str]:
  problems = []
  for name, (low, high) in RANGE_RULES.items():
    value = getattr(cfg, name)
    if low is not None and value < low:
      problems.append(f"{name}={value} は {low} 以上にしてください")
    if high is not None and value > high:
      problems.append(f"{name}={value} は {high} 以下にしてください")
  return problems


def _orderProblems(cfg: Config) -> list[str]:
  problems = []
  if cfg.videoEnd > 0 and cfg.videoEnd <= cfg.videoStart:
    problems.append(f"videoEnd={cfg.videoEnd} は videoStart={cfg.videoStart} より後にしてください")
  if cfg.cannyLow > cfg.cannyHigh:
    problems.append(f"cannyLow={cfg.cannyLow} は cannyHigh={cfg.cannyHigh} 以下にしてください")
  return problems


def validateBuiltinStyles() -> None:
  for name in BUILTIN_STYLES:
    cfg = Config()
    cfg.applyStyle(name)
    cfg.validate()


validateBuiltinStyles()
