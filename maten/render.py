"""ModernGL (OpenGL 3.3) で押し出し・光の線・グローを描き、元映像と合成する。

座標系の約束:
  - インスタンスの座標は画像ピクセル座標（左上原点・y 下向き）。
  - ベーステクスチャには画像の先頭行（上端）を t=0 として書き込む。
    したがってピクセル座標 (x, y) の色は texture(uBase, (x, y) / uRes) で引ける。
  - フレームバッファは OpenGL 流に下端が行 0 なので、読み戻し後に上下反転する。
"""

from __future__ import annotations

import moderngl
import numpy as np

from .anim import STRIDE
from .errors import RenderError

GL_VERSION = 330
BLUR_PASSES = 2          # 分離ガウシアンの反復回数（回ごとに広がりを倍にする）
BLUR_SPREAD_GROWTH = 2.0
FLOAT_BYTES = 4

VS_LINE = """
#version 330
uniform vec2 uRes;
uniform float uInset;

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
out vec2 vSrc;      // smear 用のサンプリング元（ピクセル座標）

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
  // 起点から線の内側へ uInset 戻った断面を、線に沿って引き伸ばす
  vSrc = iP0 - tangent * uInset + normal * (inCorner.y * halfWidth);

  gl_Position = vec4(pos.x / uRes.x * 2.0 - 1.0, 1.0 - pos.y / uRes.y * 2.0, 0.0, 1.0);
}
"""

FS_LINE = """
#version 330
uniform sampler2D uBase;
uniform vec2 uRes;
uniform float uSmear;       // 1.0 で元映像を引き伸ばす
uniform float uSmearBoost;

in vec2 vUv;
in vec3 vColor;
in float vAlpha;
in float vFade;
in vec2 vSrc;

out vec4 fColor;

const float CORE_START = 0.30;   // 線の芯がぼけ始める位置（法線方向 0..1）
const float TAPER_POWER = 1.4;

void main() {
  float across = abs(vUv.y);
  float core = 1.0 - smoothstep(CORE_START, 1.0, across);
  float along = clamp(vUv.x, 0.0, 1.0);
  float taper = mix(1.0, pow(1.0 - along, TAPER_POWER), vFade);

  vec3 color = vColor;
  if (uSmear > 0.0) {
    // ベーステクスチャは上端が t=0 なので、ピクセル座標をそのまま正規化して引く
    vec3 src = texture(uBase, vSrc / uRes).rgb * uSmearBoost;
    color = mix(color, src, uSmear);
  }

  float a = clamp(core * taper * vAlpha, 0.0, 1.0);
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
uniform float uBaseGain;
uniform float uLineGain;
uniform float uGlowGain;
uniform float uCover;
uniform float uZoom;
uniform float uVignette;

in vec2 vUv;
out vec4 fColor;

const float VIGNETTE_OUTER = 0.90;
const float VIGNETTE_INNER = 0.25;
const float HIGHLIGHT_KNEE = 0.22;

void main() {
  // ビートのズームは全レイヤに同じ UV で掛け、線がビルからずれないようにする
  vec2 uv = (vUv - 0.5) / (1.0 + uZoom) + 0.5;
  vec3 base = texture(uBase, vec2(uv.x, 1.0 - uv.y)).rgb * uBaseGain;
  vec4 over = texture(uOver, uv);
  vec3 glow = texture(uGlow, uv).rgb;

  float cov = clamp(over.a, 0.0, 1.0) * uCover;
  vec3 c = base * (1.0 - cov) + over.rgb * uLineGain + glow * uGlowGain;

  float r = length(vUv - 0.5);
  c *= mix(1.0, smoothstep(VIGNETTE_OUTER, VIGNETTE_INNER, r), uVignette);
  c = c / (1.0 + c * HIGHLIGHT_KNEE);   // ソフトなハイライト圧縮
  fColor = vec4(clamp(c, 0.0, 1.0), 1.0);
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
    self.progBlur = ctx.program(vertex_shader=VS_FULL, fragment_shader=FS_BLUR)
    self.progComp = ctx.program(vertex_shader=VS_FULL, fragment_shader=FS_COMP)
    self.progLine["uRes"].value = (float(self.width), float(self.height))

  def _createGeometry(self) -> None:
    """線用の四角形・全画面三角形・インスタンスバッファと VAO を用意する。"""
    ctx = self.ctx
    quad = np.array([0, -1, 0, 1, 1, -1, 1, 1], dtype="f4")
    self.quadVbo = ctx.buffer(quad.tobytes())
    full = np.array([-1, -1, 3, -1, -1, 3], dtype="f4")
    self.fullVbo = ctx.buffer(full.tobytes())
    self.instVbo = ctx.buffer(reserve=self.cfg.maxInstances * STRIDE * FLOAT_BYTES, dynamic=True)

    self.vaoLine = ctx.vertex_array(self.progLine, [
      (self.quadVbo, "2f", "inCorner"),
      (self.instVbo, "2f 2f 1f 3f 1f 1f/i", "iP0", "iP1", "iWidth", "iColor", "iAlpha", "iFade"),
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

  def _drawInstances(self, data: np.ndarray, smear: float) -> None:
    """線分インスタンスを 1 回のインスタンシング描画で描く。"""
    if data.shape[0] == 0:
      return
    data = np.ascontiguousarray(data[: self.cfg.maxInstances], dtype="f4")
    self.instVbo.write(data.tobytes())
    prog = self.progLine
    prog["uSmear"].value = float(smear)
    prog["uSmearBoost"].value = float(self.cfg.smearBoost)
    prog["uInset"].value = float(self.cfg.smearInset)
    self.baseTex.use(location=0)
    prog["uBase"].value = 0
    self.vaoLine.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=data.shape[0])

  def _drawOverlay(self, extrude: np.ndarray, glow: np.ndarray) -> None:
    """押し出しと光の線をオーバーレイ層に描く。"""
    ctx = self.ctx
    self.overFbo.use()
    ctx.clear(0.0, 0.0, 0.0, 0.0)
    ctx.enable(moderngl.BLEND)
    # 押し出し: 乗算済みアルファの over 合成（背景を覆う）
    ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
    self._drawInstances(extrude, self.cfg.smear)
    # 光の線: 色だけを加算し、アルファ（背景の被覆率）には寄与させない
    ctx.blend_func = (moderngl.ONE, moderngl.ONE, moderngl.ZERO, moderngl.ONE)
    self._drawInstances(glow, 0.0)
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

  def _composite(self, zoom: float) -> None:
    """元映像・オーバーレイ・グローを合成する。"""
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
    prog["uZoom"].value = float(zoom)
    prog["uVignette"].value = cfg.vignette
    self.vaoComp.render(moderngl.TRIANGLES, vertices=3)

  def _readback(self) -> np.ndarray:
    """合成結果を読み戻し、画像の向き（上端が先頭行）に直して返す。"""
    raw = self.outFbo.read(components=3, dtype="f1")
    img = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
    return np.flipud(img).copy()

  # -- 公開 API ----------------------------------------------------------
  def draw(self, frameRgb: np.ndarray, extrude: np.ndarray,
           glow: np.ndarray, zoom: float = 0.0) -> np.ndarray:
    """1 フレームを描画して RGB 画像 (H, W, 3) uint8 を返す。"""
    try:
      self._uploadFrame(frameRgb)
      self._drawOverlay(extrude, glow)
      self._drawGlow()
      self._composite(zoom)
      return self._readback()
    except moderngl.Error as e:
      raise RenderError(f"描画に失敗しました: {e}") from e

  def release(self) -> None:
    """GPU リソースを解放する（複数回呼んでもよい）。"""
    if self.ctx is not None:
      self.ctx.release()
      self.ctx = None
