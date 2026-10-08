"""Maten の全パラメータを 1 つの dataclass にまとめ、JSON プリセットとして読み書きする。"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, fields

from .errors import ConfigError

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
  "fps": (0.0, None),
  "width": (0, None),
  "start": (0.0, None),
  "videoStart": (0.0, None),
  "videoEnd": (0.0, None),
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
  "minContrast": (0.0, 1.0),
  "minEdgeStrength": (0.0, None),
  "cannyLow": (0.0, None),
  "cannyHigh": (0.0, None),
  "minEndOpen": (0.0, 1.0),
  "minSourceDetail": (0.0, None),
  "attack": (0.0, None),
  "decay": (0.0, None),
  "curve": (0.0, None),
  "stagger": (0.0, None),
  "energyFloor": (0.0, 1.0),
  "maxExtRel": (0.0, None),
  "extAspect": (0.0, None),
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
  "saturation": (0.0, 1.0),
  "smear": (0.0, 1.0),
  "smearBoost": (0.0, None),
  "cover": (0.0, 1.0),
  "baseGain": (0.0, None),
  "lineGain": (0.0, None),
  "glowGain": (0.0, None),
  "glowSpread": (0.0, None),
  "glowDiv": (1, None),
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
  start: float = 0.0          # 書き出しを始める位置（音源の秒）。途中の場面だけ試し書きするとき用
  duration: float = 0.0       # 書き出す長さ (秒)。0 なら start から音源の終わりまで
  videoStart: float = 0.0     # 素材動画のうち使い始める位置 (秒)
  videoEnd: float = 0.0       # 素材動画のうち使い終わる位置 (秒)。0 なら動画の終わりまで
  fitMode: str = "edit"       # edit=曲の小節に合わせてショットを並べ替える / stretch=尺を伸縮 / loop / none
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
  procScale: float = 0.65     # 検出はこの倍率に縮小して行う（大きいほど正確、遅い）
  detectEvery: int = 1        # N フレームに 1 回だけ検出し、間はフローで運ぶ（1 が最も正確）
  minLenRel: float = 0.030    # 検出する線分の最小長（検出画像の高さ比）
  maxTracks: int = 600
  matchDist: float = 14.0     # px（検出スケール基準）
  matchAngle: float = 0.22    # rad
  trackDecay: float = 0.90
  trackGain: float = 0.35
  minScore: float = 0.35
  dropAfter: int = 6
  angleReject: float = 0.0    # 0 より大きいと水平からこの角度 (rad) 以内の線を捨てる
  minEdgeStrength: float = 18.0  # 辺に沿った勾配の強さの下限。何も無い水面や空の誤検出を捨てる
  cannyLow: float = 80.0      # 線分検出（Canny）の下側しきい値。上げると弱い辺を拾わない
  cannyHigh: float = 200.0    # 線分検出（Canny）の上側しきい値
  minContrast: float = 0.10   # 辺の両側の明るさの差がこれ未満なら、外壁の模様とみなして捨てる
  minEndOpen: float = 0.20    # 辺の端の先が建物の外へ抜けている度合いの下限。模様の途中から伸びるのを防ぐ
  minSourceDetail: float = 10.0  # 引き伸ばす元の模様の濃さ（輝度のばらつき）の下限。水面や空だけの押し出しを防ぐ

  # --- アニメーション ---
  envShape: str = "spike"     # spike | hold | saw
  attack: float = 0.015
  decay: float = 0.26
  curve: float = 1.6
  stagger: float = 0.10       # 線ごとの発火ずらしの最大量 (秒)
  energyFloor: float = 0.45
  energyBand: str = "low"     # low | mid | high | onset

  extendMode: str = "both"    # forward | both | up | out
  extAspect: float = 1.0      # 伸ばす長さを面の幅の何倍にするか（1.0 で正方形に近い比率）
  maxExtRel: float = 0.35     # 伸長の上限（画面高比）
  extJitter: float = 0.25     # 線ごとに伸長をばらつかせる量 0..1
  minEdgeRel: float = 0.04    # 伸ばす辺の長さの下限（画面高比）。短い辺は伸ばさない
  minFaceRel: float = 0.0     # 伸ばす面の幅の下限（画面高比）。0 なら幅では捨てない

  # --- ビルの面の押し出し ---
  topRatio: float = 1.0       # 長い辺から順にこの割合だけを使う（1.0 で捉えた辺すべて）
  stretchDepth: float = 0.0   # 伸びた部分に貼る外壁の奥行き (px)。0 なら辺の断面だけを線状に引き伸ばす
  smearInset: float = 6.0     # 断面をサンプリングする、端点から内側へのオフセット (px)
  tipFade: float = 0.15       # 伸びた部分の先端側のうち、フェードアウトさせる割合 0..1
  faceFeather: float = 0.8    # 帯の縁をぼかす幅 (px)。小さいほど輪郭がくっきりする
  outlineWidth: float = 1.5   # 帯の縁を明るくして輪郭を立てる幅 (px)。0 で無効
  outlineGain: float = 1.7    # 縁を明るくする倍率
  avoidOverlap: bool = True   # 伸びた面どうしが重ならないように、重なる側を描かない
  maxOverlap: float = 0.1     # 許容する重なりの割合（自分の面積比）
  faceMinWidth: float = 28.0  # 面の最小幅 (px)。細い面もこの幅まで広げて、伸びた形が細長くならないようにする
  bandLengthRatio: float = 1.0  # 帯の幅を辺の長さのこの割合までは広げる（長い辺ほど大きな正方形になる）
  faceMaxRel: float = 0.8     # 面の最大幅（辺の長さ比）
  faceMaxHeightRel: float = 0.26  # 面の最大幅（画面高比）

  # --- 見た目 ---
  lineWidth: float = 2.2
  lineAlpha: float = 0.0      # 伸びた面に沿って光の線を重ねる強さ。0 で線を描かない
  baseAlpha: float = 0.0      # 元の辺を光らせる強さ。0 で線を描かない
  hue: float = 0.52
  hueSpread: float = 0.16
  saturation: float = 0.65
  colorMode: str = "palette"  # palette | frame

  smear: float = 1.0          # 1.0 で面の色を元映像の模様そのものにする（0 で palette / frame の単色）
  smearBoost: float = 1.45    # 伸びた面の明るさの倍率
  blendMode: str = "lighten"  # lighten=元映像より明るい所だけ残す / cover=背景を隠して置き換える
  cover: float = 1.0          # cover のときに背景を隠す度合い

  baseGain: float = 0.95
  lineGain: float = 1.0
  glowGain: float = 0.6
  glowSpread: float = 2.0
  glowDiv: int = 4
  vignette: float = 0.35

  # --- 仕上げ（グレーディング）---
  contrast: float = 1.10      # コントラスト。1.0 で無調整
  gradeSaturation: float = 1.12   # 彩度。1.0 で無調整
  coolShadows: float = 0.05   # 暗部を青緑へ寄せる量
  warmHighlights: float = 0.04  # 明部を暖色へ寄せる量
  grain: float = 0.030        # フィルムグレインの量
  aberration: float = 0.8     # 画面端の色収差 (px)。拍で強まる
  exposurePump: float = 0.10  # 拍に合わせた明るさの持ち上げ
  dynamicRange: float = 0.40  # 盛り上がりで演出をどれだけ強弱させるか 0..1
  sharpen: float = 0.25       # 元映像の輪郭を締める量
  fadeIn: float = 1.5         # 冒頭の黒からの立ち上がり (秒)
  fadeOut: float = 3.0        # 末尾の黒への落とし込み (秒)
  kenBurns: float = 0.05      # 1 カットの間にゆっくり寄る量
  cutPunch: float = 0.020     # カットの頭で軽く寄ってから落ち着く量
  flashAmount: float = 0.45   # サビ頭などの段差で入れる閃光の強さ
  accentExt: float = 1.6      # 段差の直後に伸びを何倍まで強めるか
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
    problems = _enumProblems(self) + _rangeProblems(self) + _orderProblems(self)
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


def _orderProblems(cfg: Config) -> list[str]:
  """前後関係のあるパラメータの矛盾を列挙する。"""
  problems = []
  if cfg.videoEnd > 0 and cfg.videoEnd <= cfg.videoStart:
    problems.append(f"videoEnd={cfg.videoEnd} は videoStart={cfg.videoStart} より後にしてください")
  return problems
