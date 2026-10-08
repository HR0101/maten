"""ModernGL (OpenGL 3.3) でビルの面の押し出し・光の線・グローを描き、元映像と合成する。

座標系の約束:
  - インスタンスの座標は画像ピクセル座標（左上原点・y 下向き）。
  - ベーステクスチャには画像の先頭行（上端）を t=0 として書き込む。
    したがってピクセル座標 (x, y) の色は texture(uBase, (x, y) / uRes) で引ける。
  - フレームバッファは OpenGL 流に下端が行 0 なので、読み戻し後に上下反転する。
"""

from __future__ import annotations

import moderngl
import numpy as np

from .anim import FACE_STRIDE, STRIDE
from .errors import RenderError

GL_VERSION = 330
BLUR_PASSES = 2          # 分離ガウシアンの反復回数（回ごとに広がりを倍にする）
BLUR_SPREAD_GROWTH = 2.0
FLOAT_BYTES = 4

VS_LINE = """
#version 330
uniform vec2 uRes;

in vec2 inCorner;   // x: 0..1（線に沿う）  y: -1..1（線の法線方向）
in vec2 iP0;
in vec2 iP1;
in float iWidth;
in vec3 iColor;
in float iAlpha;
in float iFade;

out vec2 vUv;
out vec3 vColor;
out float vAlpha;
out float vFade;

const float MIN_LEN = 1e-4;
const float MIN_WIDTH = 1.0;

void main() {
  vec2 d = iP1 - iP0;
  float len = max(length(d), MIN_LEN);
  vec2 tangent = d / len;
  vec2 normal = vec2(-tangent.y, tangent.x);
  float halfWidth = max(iWidth, MIN_WIDTH) * 0.5;

  // 両端に半幅ぶんのキャップを付ける
  float along = inCorner.x * len + (inCorner.x * 2.0 - 1.0) * halfWidth;
  vec2 pos = iP0 + tangent * along + normal * (inCorner.y * halfWidth);

  vUv = inCorner;
  vColor = iColor;
  vAlpha = iAlpha;
  vFade = iFade;
  gl_Position = vec4(pos.x / uRes.x * 2.0 - 1.0, 1.0 - pos.y / uRes.y * 2.0, 0.0, 1.0);
}
"""

FS_LINE = """
#version 330
in vec2 vUv;
in vec3 vColor;
in float vAlpha;
in float vFade;

out vec4 fColor;

const float CORE_START = 0.30;   // 線の芯がぼけ始める位置（法線方向 0..1）
const float TAPER_POWER = 1.4;

void main() {
  float core = 1.0 - smoothstep(CORE_START, 1.0, abs(vUv.y));
  float along = clamp(vUv.x, 0.0, 1.0);
  float taper = mix(1.0, pow(1.0 - along, TAPER_POWER), vFade);
  float a = clamp(core * taper * vAlpha, 0.0, 1.0);
  fColor = vec4(vColor * a, a);   // 乗算済みアルファ
}
"""

VS_FACE = """
#version 330
uniform vec2 uRes;
uniform float uInset;   // 断面をサンプリングする、端点から建物の内側へのオフセット (px)

in vec2 inCorner;   // x: 0..1（伸びる向き）  y: -1..1（帯の内側 -> 外側）
in vec2 iAnchor;    // 伸び始める辺の端点
in vec2 iTip;       // 伸びた先端
in vec2 iBand;      // 帯の範囲（伸びる向きの左法線に対する符号付き距離 px）
in float iDepth;    // 引き伸ばして貼る外壁の奥行き（0 なら断面 1 本を線状に引き伸ばす）
in float iAlpha;
in vec3 iColor;

out vec2 vUv;       // x: 伸びる向き 0..1  y: 帯の中の位置 0..1
out vec2 vSrc;      // 貼る模様のサンプリング元（ピクセル座標）
out float vBandPx;
out float vLenPx;   // 伸びた長さ (px)
out float vAlpha;
out vec3 vColor;

const float MIN_LEN = 1e-4;

void main() {
  vec2 d = iTip - iAnchor;
  float len = max(length(d), MIN_LEN);
  vec2 dir = d / len;
  vec2 normal = vec2(-dir.y, dir.x);
  float t = inCorner.y * 0.5 + 0.5;
  float across = mix(iBand.x, iBand.y, t);

  // 伸びた側は端点から先へ len、模様は端点から建物の内側へ uInset + iDepth。
  // どちらも隅の座標に対して線形なので、補間するだけで引き伸ばしが正確に貼れる
  vec2 pos = iAnchor + dir * (inCorner.x * len) + normal * across;
  vSrc = iAnchor - dir * (uInset + inCorner.x * iDepth) + normal * across;

  vUv = vec2(inCorner.x, t);
  vBandPx = abs(iBand.y - iBand.x);
  vLenPx = len;
  vAlpha = iAlpha;
  vColor = iColor;
  gl_Position = vec4(pos.x / uRes.x * 2.0 - 1.0, 1.0 - pos.y / uRes.y * 2.0, 0.0, 1.0);
}
"""

FS_FACE = """
#version 330
uniform sampler2D uBase;
uniform vec2 uRes;
uniform float uSmear;       // 1.0 で元映像の模様そのもの、0.0 で単色
uniform float uSmearBoost;
uniform float uTipFade;     // 先端側のうちフェードさせる割合
uniform float uFeather;     // 帯の縁をぼかす幅 (px)
uniform float uOutlineWidth;  // 縁を明るくする幅 (px)
uniform float uOutlineGain;   // 縁を明るくする倍率

in vec2 vUv;
in vec2 vSrc;
in float vBandPx;
in float vLenPx;
in float vAlpha;
in vec3 vColor;

out vec4 fColor;

void main() {
  float taper = 1.0;
  if (uTipFade > 0.0) {
    taper = 1.0 - smoothstep(1.0 - uTipFade, 1.0, vUv.x);
  }
  float acrossPx = vUv.y * vBandPx;
  // 帯の両縁と先端までの距離（根元は元の映像と地続きなので縁として扱わない）
  float edge = min(min(acrossPx, vBandPx - acrossPx), (1.0 - vUv.x) * vLenPx);
  float feather = uFeather > 0.0 ? smoothstep(0.0, uFeather, edge) : step(0.0, edge);

  // ベーステクスチャは上端が t=0 なので、ピクセル座標をそのまま正規化して引く
  vec3 src = texture(uBase, vSrc / uRes).rgb * uSmearBoost;
  vec3 color = mix(vColor, src, uSmear);
  if (uOutlineWidth > 0.0) {
    // 縁だけを明るくして輪郭を立てる
    float rim = 1.0 - smoothstep(uOutlineWidth, uOutlineWidth + 1.0, edge);
    color *= mix(1.0, uOutlineGain, rim);
  }

  float a = clamp(taper * feather * vAlpha, 0.0, 1.0);
  fColor = vec4(color * a, a);   // 乗算済みアルファ
}
"""

VS_FULL = """
#version 330
in vec2 inPos;
out vec2 vUv;
void main() {
  vUv = inPos * 0.5 + 0.5;
  gl_Position = vec4(inPos, 0.0, 1.0);
}
"""

FS_BLUR = """
#version 330
uniform sampler2D uTex;
uniform vec2 uDir;
in vec2 vUv;
out vec4 fColor;
const float W[5] = float[](0.227027, 0.194594, 0.121621, 0.054054, 0.016216);
void main() {
  vec4 c = texture(uTex, vUv) * W[0];
  for (int i = 1; i < 5; i++) {
    c += texture(uTex, vUv + uDir * float(i)) * W[i];
    c += texture(uTex, vUv - uDir * float(i)) * W[i];
  }
  fColor = c;
}
"""

FS_COMP = """
#version 330
uniform sampler2D uBase;
uniform sampler2D uOver;
uniform sampler2D uGlow;
uniform vec2 uRes;
uniform float uBaseGain;
uniform float uLineGain;
uniform float uGlowGain;
uniform float uCover;
uniform float uLighten;   // 1.0 なら元映像より明るい所だけを残す合成にする
uniform float uZoom;
uniform float uVignette;
// --- 仕上げ ---
uniform float uContrast;
uniform float uSaturation;
uniform float uCoolShadows;
uniform float uWarmHighlights;
uniform float uGrain;
uniform float uAberration;
uniform float uExposure;   // 拍に合わせた明るさの持ち上げ（0..1 の拍の強さ × 量）
uniform float uSharpen;    // 輪郭の締まりを足す量
uniform float uFade;       // 冒頭と末尾の黒への溶け込み 0..1
uniform float uTime;

in vec2 vUv;
out vec4 fColor;

const float VIGNETTE_OUTER = 0.90;
const float VIGNETTE_INNER = 0.25;
const float HIGHLIGHT_KNEE = 0.22;
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
const vec3 COOL = vec3(-0.5, 0.1, 0.6);
const vec3 WARM = vec3(0.6, 0.2, -0.4);

float hashNoise(vec2 p) {
  return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

vec3 plainBase(vec2 uv) {
  return texture(uBase, vec2(uv.x, 1.0 - uv.y)).rgb;
}

vec3 sampleBase(vec2 uv, vec2 shift) {
  // 画面端ほど色をずらす（色収差）。中心は素通し
  return vec3(
    texture(uBase, vec2(uv.x + shift.x, 1.0 - (uv.y + shift.y))).r,
    texture(uBase, vec2(uv.x, 1.0 - uv.y)).g,
    texture(uBase, vec2(uv.x - shift.x, 1.0 - (uv.y - shift.y))).b);
}

void main() {
  // ビートのズームは全レイヤに同じ UV で掛け、線がビルからずれないようにする
  vec2 uv = (vUv - 0.5) / (1.0 + uZoom) + 0.5;
  vec2 radial = (vUv - 0.5) * 2.0;
  vec2 shift = radial * (uAberration / uRes) * dot(radial, radial);

  vec3 base = sampleBase(uv, shift);
  if (uSharpen > 0.0) {
    // 上下左右 1 画素との差を足して、空撮の細部の締まりを出す
    vec2 px = 1.0 / uRes;
    vec3 soft = 0.25 * (plainBase(uv + vec2(px.x, 0.0)) + plainBase(uv - vec2(px.x, 0.0))
                      + plainBase(uv + vec2(0.0, px.y)) + plainBase(uv - vec2(0.0, px.y)));
    base += uSharpen * (base - soft);
  }
  base *= uBaseGain;
  vec4 over = texture(uOver, uv);
  vec3 glow = texture(uGlow, uv).rgb;

  // lighten: 伸ばした面が元映像より明るい所だけ残る。暗い水面や空へ伸びても板が浮かない
  vec3 layer = over.rgb * uLineGain;
  float cov = clamp(over.a, 0.0, 1.0) * uCover;
  vec3 c = mix(base * (1.0 - cov) + layer, max(base, layer), uLighten);
  c += glow * uGlowGain;
  c *= 1.0 + uExposure;

  // グレーディング: コントラスト -> 彩度 -> 暗部と明部の色味
  c = clamp(c, 0.0, 4.0);
  c = (c - 0.5) * uContrast + 0.5;
  float l = dot(max(c, 0.0), LUMA);
  c = mix(vec3(l), c, uSaturation);
  c += uCoolShadows * COOL * (1.0 - smoothstep(0.0, 0.45, l));
  c += uWarmHighlights * WARM * smoothstep(0.35, 1.0, l);

  float r = length(vUv - 0.5);
  c *= mix(1.0, smoothstep(VIGNETTE_OUTER, VIGNETTE_INNER, r), uVignette);
  c = c / (1.0 + max(c, 0.0) * HIGHLIGHT_KNEE);   // ソフトなハイライト圧縮

  // フィルムグレイン（暗部に多めに乗せる）
  float noise = hashNoise(vUv * uRes + vec2(uTime * 37.0, uTime * 17.0)) - 0.5;
  c += noise * uGrain * (1.0 - 0.6 * clamp(l, 0.0, 1.0));
  fColor = vec4(clamp(c * uFade, 0.0, 1.0), 1.0);
}
"""


def _createContext() -> moderngl.Context:
  """ウィンドウを持たない OpenGL コンテキストを作る。"""
  try:
    return moderngl.create_standalone_context(require=GL_VERSION)
  except Exception as e:  # バックエンドごとに例外型が異なるため、まとめて原因を添えて包む
    raise RenderError(f"OpenGL 3.3 のコンテキストを作成できません: {e}") from e


class Renderer:
  def __init__(self, width: int, height: int, cfg):
    self.width, self.height = width, height
    self.cfg = cfg
    self.ctx = _createContext()
    try:
      self._createTargets()
      self._createPrograms()
      self._createGeometry()
    except moderngl.Error as e:
      self.release()
      raise RenderError(f"GPU リソースの初期化に失敗しました: {e}") from e

  # -- 初期化 ------------------------------------------------------------
  def _createTargets(self) -> None:
    """元映像テクスチャと各パスの描画先を用意する。"""
    ctx = self.ctx
    size = (self.width, self.height)
    self.baseTex = ctx.texture(size, 3, dtype="f1")
    self.baseTex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    self.baseTex.repeat_x = False
    self.baseTex.repeat_y = False

    self.overTex = ctx.texture(size, 4, dtype="f2")
    self.overTex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    self.overFbo = ctx.framebuffer(color_attachments=[self.overTex])

    glowDiv = max(1, self.cfg.glowDiv)
    self.glowWidth = max(1, self.width // glowDiv)
    self.glowHeight = max(1, self.height // glowDiv)
    self.blurTex = []
    self.blurFbo = []
    for _ in range(2):
      tex = ctx.texture((self.glowWidth, self.glowHeight), 4, dtype="f2")
      tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
      self.blurTex.append(tex)
      self.blurFbo.append(ctx.framebuffer(color_attachments=[tex]))

    self.outTex = ctx.texture(size, 3, dtype="f1")
    self.outFbo = ctx.framebuffer(color_attachments=[self.outTex])

  def _createPrograms(self) -> None:
    """シェーダをコンパイルする。"""
    ctx = self.ctx
    self.progLine = ctx.program(vertex_shader=VS_LINE, fragment_shader=FS_LINE)
    self.progFace = ctx.program(vertex_shader=VS_FACE, fragment_shader=FS_FACE)
    self.progBlur = ctx.program(vertex_shader=VS_FULL, fragment_shader=FS_BLUR)
    self.progComp = ctx.program(vertex_shader=VS_FULL, fragment_shader=FS_COMP)
    res = (float(self.width), float(self.height))
    self.progLine["uRes"].value = res
    self.progFace["uRes"].value = res
    self.progFace["uFeather"].value = float(self.cfg.faceFeather)
    self.progFace["uOutlineWidth"].value = float(self.cfg.outlineWidth)
    self.progFace["uOutlineGain"].value = float(self.cfg.outlineGain)

  def _createGeometry(self) -> None:
    """線用の四角形・全画面三角形・インスタンスバッファと VAO を用意する。"""
    ctx = self.ctx
    quad = np.array([0, -1, 0, 1, 1, -1, 1, 1], dtype="f4")
    self.quadVbo = ctx.buffer(quad.tobytes())
    full = np.array([-1, -1, 3, -1, -1, 3], dtype="f4")
    self.fullVbo = ctx.buffer(full.tobytes())
    stride = max(STRIDE, FACE_STRIDE)
    self.instVbo = ctx.buffer(reserve=self.cfg.maxInstances * stride * FLOAT_BYTES, dynamic=True)

    self.vaoLine = ctx.vertex_array(self.progLine, [
      (self.quadVbo, "2f", "inCorner"),
      (self.instVbo, "2f 2f 1f 3f 1f 1f/i", "iP0", "iP1", "iWidth", "iColor", "iAlpha", "iFade"),
    ])
    self.vaoFace = ctx.vertex_array(self.progFace, [
      (self.quadVbo, "2f", "inCorner"),
      (self.instVbo, "2f 2f 2f 1f 1f 3f/i", "iAnchor", "iTip", "iBand", "iDepth", "iAlpha", "iColor"),
    ])
    self.vaoBlur = ctx.vertex_array(self.progBlur, [(self.fullVbo, "2f", "inPos")])
    self.vaoComp = ctx.vertex_array(self.progComp, [(self.fullVbo, "2f", "inPos")])

  # -- 各パス ------------------------------------------------------------
  def _uploadFrame(self, frameRgb: np.ndarray) -> None:
    """元映像フレームをベーステクスチャへ転送する。"""
    expected = (self.height, self.width, 3)
    if frameRgb.shape != expected or frameRgb.dtype != np.uint8:
      raise RenderError(f"フレームの形式が不正です: {frameRgb.shape} {frameRgb.dtype}（期待: {expected} uint8）")
    self.baseTex.write(np.ascontiguousarray(frameRgb).tobytes())

  def _uploadInstances(self, data: np.ndarray, stride: int) -> int:
    """インスタンス配列を GPU へ送り、描画する件数を返す。"""
    count = min(data.shape[0], self.cfg.maxInstances)
    if count == 0:
      return 0
    packed = np.ascontiguousarray(data[:count, :stride], dtype="f4")
    self.instVbo.write(packed.tobytes())
    return count

  def _drawFaces(self, faces: np.ndarray) -> None:
    """ビルの面の押し出しを 1 回のインスタンシング描画で描く。"""
    count = self._uploadInstances(faces, FACE_STRIDE)
    if count == 0:
      return
    cfg = self.cfg
    prog = self.progFace
    prog["uSmear"].value = float(cfg.smear)
    prog["uSmearBoost"].value = float(cfg.smearBoost)
    prog["uTipFade"].value = float(cfg.tipFade)
    prog["uInset"].value = float(cfg.smearInset)
    self.baseTex.use(location=0)
    prog["uBase"].value = 0
    self.vaoFace.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=count)

  def _drawLines(self, lines: np.ndarray) -> None:
    """光の線を 1 回のインスタンシング描画で描く。"""
    count = self._uploadInstances(lines, STRIDE)
    if count == 0:
      return
    self.vaoLine.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=count)

  def _drawOverlay(self, faces: np.ndarray, lines: np.ndarray) -> None:
    """面の押し出しと光の線をオーバーレイ層に描く。"""
    ctx = self.ctx
    self.overFbo.use()
    ctx.clear(0.0, 0.0, 0.0, 0.0)
    ctx.enable(moderngl.BLEND)
    # 面: 乗算済みアルファの over 合成（背景を覆う）
    ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
    self._drawFaces(faces)
    # 光の線: 色だけを加算し、アルファ（背景の被覆率）には寄与させない
    ctx.blend_func = (moderngl.ONE, moderngl.ONE, moderngl.ZERO, moderngl.ONE)
    self._drawLines(lines)
    ctx.disable(moderngl.BLEND)

  def _blurPass(self, srcTex, dstIndex: int, direction: tuple) -> None:
    """1 方向のガウシアンぼかしを 1 回かける。"""
    self.blurFbo[dstIndex].use()
    self.ctx.clear(0.0, 0.0, 0.0, 0.0)
    srcTex.use(location=0)
    self.progBlur["uTex"].value = 0
    self.progBlur["uDir"].value = direction
    self.vaoBlur.render(moderngl.TRIANGLES, vertices=3)

  def _drawGlow(self) -> None:
    """オーバーレイ層を縮小しつつ分離ガウシアンでぼかしてグローを作る。"""
    srcTex = self.overTex
    spread = self.cfg.glowSpread
    for _ in range(BLUR_PASSES):
      self._blurPass(srcTex, 0, (spread / self.glowWidth, 0.0))
      self._blurPass(self.blurTex[0], 1, (0.0, spread / self.glowHeight))
      srcTex = self.blurTex[1]
      spread *= BLUR_SPREAD_GROWTH

  def _composite(self, zoom: float, beat: float, intensity: float, time: float,
                 flash: float, fade: float) -> None:
    """元映像・オーバーレイ・グローを合成し、仕上げ（色・粒子・色収差）を掛ける。"""
    cfg = self.cfg
    self.outFbo.use()
    self.ctx.clear(0.0, 0.0, 0.0, 1.0)
    self.baseTex.use(location=0)
    self.overTex.use(location=1)
    self.blurTex[1].use(location=2)
    prog = self.progComp
    prog["uBase"].value = 0
    prog["uOver"].value = 1
    prog["uGlow"].value = 2
    prog["uBaseGain"].value = cfg.baseGain
    prog["uLineGain"].value = cfg.lineGain
    prog["uGlowGain"].value = cfg.glowGain
    prog["uCover"].value = cfg.cover
    prog["uLighten"].value = 1.0 if cfg.blendMode == "lighten" else 0.0
    prog["uZoom"].value = float(zoom)
    prog["uVignette"].value = cfg.vignette
    prog["uRes"].value = (float(self.width), float(self.height))
    prog["uContrast"].value = cfg.contrast
    prog["uSaturation"].value = cfg.gradeSaturation
    prog["uCoolShadows"].value = cfg.coolShadows
    prog["uWarmHighlights"].value = cfg.warmHighlights
    prog["uGrain"].value = cfg.grain
    # 盛り上がりに応じて、色収差とグローを強める
    prog["uAberration"].value = cfg.aberration * (0.4 + 0.6 * intensity) * (0.5 + 0.5 * beat)
    prog["uExposure"].value = cfg.exposurePump * beat * (0.4 + 0.6 * intensity) + cfg.flashAmount * flash
    prog["uGlowGain"].value = cfg.glowGain * (0.7 + 0.5 * intensity)
    prog["uTime"].value = float(time)
    prog["uSharpen"].value = cfg.sharpen
    prog["uFade"].value = float(fade)
    self.vaoComp.render(moderngl.TRIANGLES, vertices=3)

  def _readback(self) -> np.ndarray:
    """合成結果を読み戻し、画像の向き（上端が先頭行）に直して返す。"""
    raw = self.outFbo.read(components=3, dtype="f1")
    img = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
    return np.flipud(img).copy()

  # -- 公開 API ----------------------------------------------------------
  def draw(self, frameRgb: np.ndarray, faces: np.ndarray, lines: np.ndarray,
           zoom: float = 0.0, beat: float = 0.0, intensity: float = 1.0,
           time: float = 0.0, flash: float = 0.0, fade: float = 1.0) -> np.ndarray:
    """1 フレームを描画して RGB 画像 (H, W, 3) uint8 を返す。"""
    try:
      self._uploadFrame(frameRgb)
      self._drawOverlay(faces, lines)
      self._drawGlow()
      self._composite(zoom, beat, intensity, time, flash, fade)
      return self._readback()
    except moderngl.Error as e:
      raise RenderError(f"描画に失敗しました: {e}") from e

  def release(self) -> None:
    """GPU リソースを解放する（複数回呼んでもよい）。"""
    if self.ctx is not None:
      self.ctx.release()
      self.ctx = None
