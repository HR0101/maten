"""Maten の全パラメータを 1 つの dataclass にまとめ、JSON プリセットとして読み書きする。"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, fields

from .errors import ConfigError

# 列挙型パラメータの許容値
ENUM_CHOICES = {
  "fitMode": ("stretch", "loop", "none"),
  "x264Preset": (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
  ),
  "envShape": ("spike", "hold", "saw"),
  "energyBand": ("low", "mid", "high", "onset"),
  "extendMode": ("forward", "both", "up", "out"),
  "colorMode": ("palette", "frame"),
}

# 数値パラメータの許容範囲 (下限, 上限)。None はその側に制限なし
RANGE_RULES = {
  "fps": (0.0, None),
  "width": (0, None),
  "duration": (0.0, None),
  "cutThreshold": (0.0, 1.0),
  "crf": (0, 51),
  "bpm": (0.0, None),
  "subdiv": (1, None),
  "procScale": (0.15, 1.0),
  "detectEvery": (1, None),
  "minLenRel": (0.0, 1.0),
  "maxTracks": (1, None),
  "matchDist": (0.0, None),
  "matchAngle": (0.0, None),
  "trackDecay": (0.0, 1.0),
  "trackGain": (0.0, 1.0),
  "minScore": (0.0, 1.0),
  "dropAfter": (1, None),
  "angleReject": (0.0, None),
  "attack": (0.0, None),
  "decay": (0.0, None),
  "curve": (0.0, None),
  "stagger": (0.0, None),
  "energyFloor": (0.0, 1.0),
  "maxExtRel": (0.0, None),
  "lenBias": (0.0, 1.0),
  "extJitter": (0.0, 1.0),
  "lineWidth": (0.0, None),
  "extrudeWidth": (0.0, None),
  "baseAlpha": (0.0, 1.0),
  "saturation": (0.0, 1.0),
  "smear": (0.0, 1.0),
  "smearInset": (0.0, None),
  "smearBoost": (0.0, None),
  "cover": (0.0, 1.0),
  "baseGain": (0.0, None),
  "lineGain": (0.0, None),
  "glowGain": (0.0, None),
  "glowSpread": (0.0, None),
  "glowDiv": (1, None),
  "vignette": (0.0, 1.0),
  "zoomAmt": (0.0, None),
  "maxInstances": (1, None),
}


@dataclass
class Config:
  # --- 入出力 ---
  video: str = ""
  audio: str = ""
  out: str = "out.mp4"
  fps: float = 0.0            # 0 なら入力動画の fps を使う
  width: int = 0              # 0 なら原寸
  duration: float = 0.0       # 0 なら音源の長さ
  fitMode: str = "stretch"    # stretch=映像を音源の長さへ伸縮 / loop=繰り返す / none=そのまま
  stretchBlend: bool = True   # stretch 時に隣接フレームをクロスフェードして滑らかにする
  cutThreshold: float = 0.03  # シーンチェンジ判定の閾値（縮小画像の平均輝度差 0..1）。0 で無効
  autoLetterbox: bool = True  # 上下左右の黒帯を自動検出し、その境界を線として拾わない
  crf: int = 16
  x264Preset: str = "slow"

  # --- 音楽解析 ---
  bpm: float = 0.0            # 0 なら自動推定。指定するとテンポを固定する
  subdiv: int = 1             # 1=4分, 2=8分, 4=16分 でパルスを刻む
  beatOffset: float = 0.0     # 手動の同期補正 (秒)。正で映像側が遅れる

  # --- 線分検出 ---
  procScale: float = 0.5      # 検出はこの倍率に縮小して行う（速度）
  detectEvery: int = 2        # N フレームに 1 回だけ検出し、間はフローで運ぶ
  minLenRel: float = 0.030    # 検出する線分の最小長（検出画像の高さ比）
  maxTracks: int = 600
  matchDist: float = 14.0     # px（検出スケール基準）
  matchAngle: float = 0.22    # rad
  trackDecay: float = 0.90
  trackGain: float = 0.35
  minScore: float = 0.35
  dropAfter: int = 6
  angleReject: float = 0.0    # 0 より大きいと水平からこの角度 (rad) 以内の線を捨てる

  # --- アニメーション ---
  envShape: str = "spike"     # spike | hold | saw
  attack: float = 0.015
  decay: float = 0.26
  curve: float = 1.6
  stagger: float = 0.10       # 線ごとの発火ずらしの最大量 (秒)
  energyFloor: float = 0.45
  energyBand: str = "low"     # low | mid | high | onset

  extendMode: str = "both"    # forward | both | up | out
  maxExtRel: float = 0.35     # 画面高に対する最大伸長
  lenBias: float = 0.5        # 元の線分長に比例させる度合い 0..1
  extJitter: float = 0.6

  # --- 見た目 ---
  lineWidth: float = 2.2
  extrudeWidth: float = 3.0
  baseAlpha: float = 0.35
  hue: float = 0.52
  hueSpread: float = 0.16
  saturation: float = 0.65
  colorMode: str = "palette"  # palette | frame

  smear: float = 1.0          # 1.0 で元映像のピクセルを引き伸ばす
  smearInset: float = 8.0     # 断面をサンプリングする内側オフセット (px)
  smearBoost: float = 1.25
  cover: float = 1.0          # 押し出しが背景を隠す度合い

  baseGain: float = 0.85
  lineGain: float = 1.0
  glowGain: float = 0.9
  glowSpread: float = 2.0
  glowDiv: int = 4
  vignette: float = 0.35
  zoomAmt: float = 0.012      # ビートでの寄りパルス

  maxInstances: int = 40000

  @staticmethod
  def load(path: str) -> "Config":
    """JSON プリセットを読み込んで Config を作る。"""
    cfg = Config()
    cfg.update(_readJson(path), source=path)
    return cfg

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
    """列挙値と数値範囲を検査し、問題があればまとめて ConfigError を送出する。"""
    problems = _enumProblems(self) + _rangeProblems(self)
    if problems:
      raise ConfigError("設定値が不正です:\n  - " + "\n  - ".join(problems))

  def save(self, path: str) -> None:
    """現在の設定を JSON プリセットとして保存する。"""
    try:
      with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        f.write("\n")
    except OSError as e:
      raise ConfigError(f"プリセットを保存できません: {path} ({e})") from e


def _warn(message: str) -> None:
  """警告を標準エラーへ出す。"""
  print(f"[warn] {message}", file=sys.stderr)


def _readJson(path: str) -> dict:
  """プリセットファイルを読み、最上位が JSON オブジェクトであることを確かめる。"""
  try:
    with open(path, "r", encoding="utf-8") as f:
      data = json.load(f)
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
  """JSON 由来の値をフィールドの型へ揃える。変換できなければ ConfigError。"""
  # bool は int の派生クラスなので、int より先に判定する
  if isinstance(default, bool):
    if isinstance(value, bool):
      return value
  elif isinstance(default, int):
    if isinstance(value, int) and not isinstance(value, bool):
      return value
    if isinstance(value, float) and value.is_integer():
      return int(value)
  elif isinstance(default, float):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
      return float(value)
  elif isinstance(default, str):
    if isinstance(value, str):
      return value
  expected = type(default).__name__
  raise ConfigError(f"{key} の型が不正です: {value!r}（期待する型: {expected}）")


def _enumProblems(cfg: Config) -> list[str]:
  """列挙型パラメータのうち許容値に無いものを列挙する。"""
  problems = []
  for name, choices in ENUM_CHOICES.items():
    value = getattr(cfg, name)
    if value not in choices:
      problems.append(f"{name}={value!r} は {' | '.join(choices)} のいずれかにしてください")
  return problems


def _rangeProblems(cfg: Config) -> list[str]:
  """数値パラメータのうち許容範囲の外にあるものを列挙する。"""
  problems = []
  for name, (low, high) in RANGE_RULES.items():
    value = getattr(cfg, name)
    if low is not None and value < low:
      problems.append(f"{name}={value} は {low} 以上にしてください")
    if high is not None and value > high:
      problems.append(f"{name}={value} は {high} 以下にしてください")
  return problems
