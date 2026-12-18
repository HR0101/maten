"""ModernGL (OpenGL 3.3) でビルの面の押し出し・光の線・グローを描き、元映像と合成する。"""

from __future__ import annotations

from importlib import resources
import os
from pathlib import Path
import sys
from typing import Any, Protocol, runtime_checkable

import moderngl
import numpy as np

from .anim import FACE_STRIDE, STRIDE
from .errors import RenderError

GL_VERSION = 330
BLUR_PASSES = 2
BLUR_SPREAD_GROWTH = 2.0
FLOAT_BYTES = 4


def _load_shader(name: str) -> str:
  """maten.shaders パッケージから GLSL ソースを読み込む。"""
  try:
    return resources.files("maten.shaders").joinpath(name).read_text(encoding="utf-8")
  except (FileNotFoundError, ModuleNotFoundError, OSError):
    fallback = Path(__file__).resolve().parent / "shaders" / name
    if fallback.is_file():
      return fallback.read_text(encoding="utf-8")
    raise RenderError(f"シェーダファイルが見つかりません: {name}")


@runtime_checkable
class BaseRenderer(Protocol):
  """ModernGLRenderer とヘッドレス NullRenderer の共通インターフェース。"""

  width: int
  height: int

  def draw(
    self,
    frameRgb: np.ndarray | None,
    faces: np.ndarray | None,
    lines: np.ndarray | None,
    zoom: float = 0.0,
    beat: float = 0.0,
    intensity: float = 1.0,
    time: float = 0.0,
    flash: float = 0.0,
    fade: float = 1.0,
  ) -> np.ndarray:
    ...

  def release(self) -> None:
    ...

  def __enter__(self) -> BaseRenderer:
    ...

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    ...


class NullRenderer:
  """GPU / OpenGL なしで動作するヘッドレス・CI テスト用レンダラ。"""

  def __init__(self, width: int, height: int, cfg: Any = None) -> None:
    self.width = int(width)
    self.height = int(height)
    self.cfg = cfg
    self._released = False

  def draw(
    self,
    frameRgb: np.ndarray | None,
    faces: np.ndarray | None,
    lines: np.ndarray | None,
    zoom: float = 0.0,
    beat: float = 0.0,
    intensity: float = 1.0,
    time: float = 0.0,
    flash: float = 0.0,
    fade: float = 1.0,
  ) -> np.ndarray:
    del faces, lines, zoom, beat, intensity, time, flash, fade
    if self._released:
      raise RenderError("NullRenderer は既に解放されています")
    if frameRgb is not None:
      arr = np.asarray(frameRgb, dtype=np.uint8)
      if arr.shape == (self.height, self.width, 3):
        return arr.copy()
    return np.zeros((self.height, self.width, 3), dtype=np.uint8)

  def release(self) -> None:
    self._released = True

  def __enter__(self) -> NullRenderer:
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.release()


def _createContext() -> moderngl.Context:
  """ウィンドウを持たない OpenGL 3.3 コンテキストを作る（Linux ヘッドレスでは EGL も試行）。"""
  attempts: list[dict[str, Any]] = (
    [{"require": GL_VERSION, "backend": "egl"}, {"require": GL_VERSION}]
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
    else [{"require": GL_VERSION}]
  )
  lastErr: Exception | None = None
  for kwargs in attempts:
    try:
      return moderngl.create_standalone_context(**kwargs)
    except Exception as e:
      lastErr = e
  raise RenderError(f"OpenGL 3.3 のコンテキストを作成できません: {lastErr}") from lastErr


class ModernGLRenderer:
  """ModernGL によるビル側面テクスチャ押し出し＋HDRグロー＋ACES合成レンダラ。"""

  def __init__(self, width: int, height: int, cfg: Any) -> None:
    self.width, self.height = int(width), int(height)
    self.cfg = cfg
    self._released = False
    self._warnedMaxInstances = False

    self.ctx: moderngl.Context | None = _createContext()
    self.baseTex: moderngl.Texture | None = None
    self.overTex: moderngl.Texture | None = None
    self.overFbo: moderngl.Framebuffer | None = None
    self.blurTex: list[moderngl.Texture] = []
    self.blurFbo: list[moderngl.Framebuffer] = []
    self.outTex: moderngl.Texture | None = None
    self.outFbo: moderngl.Framebuffer | None = None

    self.progLine: moderngl.Program | None = None
    self.progFace: moderngl.Program | None = None
    self.progBlur: moderngl.Program | None = None
    self.progComp: moderngl.Program | None = None

    self.quadVbo: moderngl.Buffer | None = None
    self.fullVbo: moderngl.Buffer | None = None
    self.instVbo: moderngl.Buffer | None = None
    self.vaoLine: moderngl.VertexArray | None = None
    self.vaoFace: moderngl.VertexArray | None = None
    self.vaoBlur: moderngl.VertexArray | None = None
    self.vaoComp: moderngl.VertexArray | None = None

    try:
      self._createTargets()
      self._createPrograms()
      self._createGeometry()
    except (moderngl.Error, RenderError) as e:
      self.release()
      raise RenderError(f"GPU リソースの初期化に失敗しました: {e}") from e

  def _makeTarget(
    self,
    size: tuple[int, int],
    components: int,
    dtype: str,
    withFbo: bool = True,
  ) -> tuple[moderngl.Texture, moderngl.Framebuffer | None]:
    assert self.ctx is not None
    tex = self.ctx.texture(size, components, dtype=dtype)
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = False
    tex.repeat_y = False
    fbo = self.ctx.framebuffer(color_attachments=[tex]) if withFbo else None
    return tex, fbo

  def _createTargets(self) -> None:
    size = (self.width, self.height)
    self.baseTex, _ = self._makeTarget(size, 3, "f1", withFbo=False)
    self.overTex, self.overFbo = self._makeTarget(size, 4, "f2", withFbo=True)

    glowDiv = max(1, int(getattr(self.cfg, "glowDiv", 4)))
    self.glowWidth = max(1, self.width // glowDiv)
    self.glowHeight = max(1, self.height // glowDiv)
    self.blurTex = []
    self.blurFbo = []
    for _ in range(2):
      tex, fbo = self._makeTarget((self.glowWidth, self.glowHeight), 4, "f2", withFbo=True)
      assert fbo is not None
      self.blurTex.append(tex)
      self.blurFbo.append(fbo)

    self.outTex, self.outFbo = self._makeTarget(size, 3, "f1", withFbo=True)

  def _createPrograms(self) -> None:
    assert self.ctx is not None
    self.progLine = self.ctx.program(
      vertex_shader=_load_shader("line.vert"),
      fragment_shader=_load_shader("line.frag"),
    )
    self.progFace = self.ctx.program(
      vertex_shader=_load_shader("face.vert"),
      fragment_shader=_load_shader("face.frag"),
    )
    self.progBlur = self.ctx.program(
      vertex_shader=_load_shader("fullscreen.vert"),
      fragment_shader=_load_shader("blur.frag"),
    )
    self.progComp = self.ctx.program(
      vertex_shader=_load_shader("fullscreen.vert"),
      fragment_shader=_load_shader("composite.frag"),
    )
    res = (float(self.width), float(self.height))
    self.progLine["uRes"].value = res
    self.progFace["uRes"].value = res
    self.progFace["uFeather"].value = float(self.cfg.faceFeather)
    self.progFace["uOutlineWidth"].value = float(self.cfg.outlineWidth)
    self.progFace["uOutlineGain"].value = float(self.cfg.outlineGain)

  def _createGeometry(self) -> None:
    assert self.ctx is not None
    quad = np.array([0, -1, 0, 1, 1, -1, 1, 1], dtype="f4")
    self.quadVbo = self.ctx.buffer(quad.tobytes())
    full = np.array([-1, -1, 3, -1, -1, 3], dtype="f4")
    self.fullVbo = self.ctx.buffer(full.tobytes())
    stride = max(STRIDE, FACE_STRIDE)
    initCount = max(1, min(int(getattr(self.cfg, "maxInstances", 4096)), 4096))
    self.instVbo = self.ctx.buffer(reserve=initCount * stride * FLOAT_BYTES, dynamic=True)

    self.vaoLine = self.ctx.vertex_array(self.progLine, [
      (self.quadVbo, "2f", "inCorner"),
      (self.instVbo, "2f 2f 1f 3f 1f 1f/i", "iP0", "iP1", "iWidth", "iColor", "iAlpha", "iFade"),
    ])
    self.vaoFace = self.ctx.vertex_array(self.progFace, [
      (self.quadVbo, "2f", "inCorner"),
      (self.instVbo, "2f 2f 2f 1f 1f 3f/i", "iAnchor", "iTip", "iBand", "iDepth", "iAlpha", "iColor"),
    ])
    self.vaoBlur = self.ctx.vertex_array(self.progBlur, [(self.fullVbo, "2f", "inPos")])
    self.vaoComp = self.ctx.vertex_array(self.progComp, [(self.fullVbo, "2f", "inPos")])

  def _uploadFrame(self, frameRgb: np.ndarray | None) -> None:
    assert self.baseTex is not None
    if frameRgb is None:
      self.baseTex.write(bytes(self.width * self.height * 3))
      return
    expected = (self.height, self.width, 3)
    arr = np.ascontiguousarray(frameRgb, dtype=np.uint8)
    if arr.shape != expected:
      raise RenderError(f"フレームの形式が不正です: {arr.shape}（期待: {expected} uint8）")
    self.baseTex.write(arr.tobytes())

  def _uploadInstances(self, data: np.ndarray | None, stride: int) -> int:
    if data is None:
      return 0
    arr = np.asarray(data)
    if arr.size == 0:
      return 0
    if arr.ndim != 2 or arr.shape[1] != stride:
      raise RenderError(f"インスタンス配列の形状が不正です: (N, {stride}) が必要ですが {arr.shape}")

    count = arr.shape[0]
    limit = int(getattr(self.cfg, "maxInstances", 40000))
    if count > limit:
      if not self._warnedMaxInstances:
        print(
          f"[warn] インスタンス数 ({count}) が maxInstances ({limit}) を超えたため切り詰めます",
          file=sys.stderr,
        )
        self._warnedMaxInstances = True
      count = limit

    packed = np.ascontiguousarray(arr[:count, :stride], dtype="f4")
    assert self.instVbo is not None
    reqBytes = packed.nbytes
    if reqBytes > self.instVbo.size:
      self.instVbo.orphan(size=max(reqBytes, self.instVbo.size * 2))
    self.instVbo.write(packed.tobytes())
    return count

  def _drawFaces(self, faces: np.ndarray | None) -> None:
    count = self._uploadInstances(faces, FACE_STRIDE)
    if count == 0:
      return
    assert self.progFace is not None and self.baseTex is not None and self.vaoFace is not None
    self.progFace["uSmear"].value = float(self.cfg.smear)
    self.progFace["uSmearBoost"].value = float(self.cfg.smearBoost)
    self.progFace["uTipFade"].value = float(self.cfg.tipFade)
    self.progFace["uInset"].value = float(self.cfg.smearInset)
    self.baseTex.use(location=0)
    self.progFace["uBase"].value = 0
    self.vaoFace.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=count)

  def _drawLines(self, lines: np.ndarray | None) -> None:
    count = self._uploadInstances(lines, STRIDE)
    if count == 0:
      return
    assert self.vaoLine is not None
    self.vaoLine.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=count)

  def _drawOverlay(self, faces: np.ndarray | None, lines: np.ndarray | None) -> None:
    assert self.ctx is not None and self.overFbo is not None
    self.overFbo.use()
    self.ctx.viewport = (0, 0, self.width, self.height)
    self.ctx.clear(0.0, 0.0, 0.0, 0.0)
    self.ctx.enable(moderngl.BLEND)
    self.ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
    self._drawFaces(faces)
    self.ctx.blend_func = (moderngl.ONE, moderngl.ONE, moderngl.ZERO, moderngl.ONE)
    self._drawLines(lines)
    self.ctx.disable(moderngl.BLEND)

  def _blurPass(self, srcTex: moderngl.Texture, dstIndex: int, direction: tuple[float, float]) -> None:
    assert self.ctx is not None and self.progBlur is not None and self.vaoBlur is not None
    self.blurFbo[dstIndex].use()
    self.ctx.clear(0.0, 0.0, 0.0, 0.0)
    srcTex.use(location=0)
    self.progBlur["uTex"].value = 0
    self.progBlur["uDir"].value = direction
    self.vaoBlur.render(moderngl.TRIANGLES, vertices=3)

  def _drawGlow(self) -> None:
    assert self.ctx is not None and self.overTex is not None
    self.ctx.viewport = (0, 0, self.glowWidth, self.glowHeight)
    srcTex = self.overTex
    spread = float(self.cfg.glowSpread)
    for _ in range(BLUR_PASSES):
      self._blurPass(srcTex, 0, (spread / self.glowWidth, 0.0))
      self._blurPass(self.blurTex[0], 1, (0.0, spread / self.glowHeight))
      srcTex = self.blurTex[1]
      spread *= BLUR_SPREAD_GROWTH

  def _composite(
    self,
    zoom: float,
    beat: float,
    intensity: float,
    time: float,
    flash: float,
    fade: float,
  ) -> None:
    assert self.ctx is not None and self.outFbo is not None
    assert self.baseTex is not None and self.overTex is not None
    assert self.progComp is not None and self.vaoComp is not None
    cfg = self.cfg
    self.outFbo.use()
    self.ctx.viewport = (0, 0, self.width, self.height)
    self.ctx.clear(0.0, 0.0, 0.0, 1.0)
    self.baseTex.use(location=0)
    self.overTex.use(location=1)
    self.blurTex[1].use(location=2)
    prog = self.progComp
    prog["uBase"].value = 0
    prog["uOver"].value = 1
    prog["uGlow"].value = 2
    prog["uBaseGain"].value = float(cfg.baseGain)
    prog["uLineGain"].value = float(cfg.lineGain)
    prog["uGlowGain"].value = float(cfg.glowGain) * (0.7 + 0.5 * float(intensity))
    prog["uCover"].value = float(cfg.cover)
    prog["uLighten"].value = 1.0 if cfg.blendMode == "lighten" else 0.0
    prog["uZoom"].value = float(zoom)
    prog["uVignette"].value = float(cfg.vignette)
    prog["uRes"].value = (float(self.width), float(self.height))
    prog["uContrast"].value = float(cfg.contrast)
    prog["uSaturation"].value = float(cfg.gradeSaturation)
    prog["uCoolShadows"].value = float(cfg.coolShadows)
    prog["uWarmHighlights"].value = float(cfg.warmHighlights)
    prog["uGrain"].value = float(cfg.grain)
    prog["uAberration"].value = float(cfg.aberration) * (0.4 + 0.6 * float(intensity)) * (0.5 + 0.5 * float(beat))
    prog["uExposure"].value = float(cfg.exposurePump) * float(beat) * (0.4 + 0.6 * float(intensity)) + float(cfg.flashAmount) * float(flash)
    prog["uTime"].value = float(time)
    prog["uSharpen"].value = float(cfg.sharpen)
    prog["uFade"].value = float(fade)
    self.vaoComp.render(moderngl.TRIANGLES, vertices=3)

  def _readback(self) -> np.ndarray:
    assert self.outFbo is not None
    raw = self.outFbo.read(components=3, dtype="f1")
    img = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
    return np.flipud(img).copy()

  def draw(
    self,
    frameRgb: np.ndarray | None,
    faces: np.ndarray | None,
    lines: np.ndarray | None,
    zoom: float = 0.0,
    beat: float = 0.0,
    intensity: float = 1.0,
    time: float = 0.0,
    flash: float = 0.0,
    fade: float = 1.0,
  ) -> np.ndarray:
    if self._released or self.ctx is None:
      raise RenderError("ModernGLRenderer は既に解放されています")
    try:
      self._uploadFrame(frameRgb)
      self._drawOverlay(faces, lines)
      self._drawGlow()
      self._composite(zoom, beat, intensity, time, flash, fade)
      return self._readback()
    except moderngl.Error as e:
      raise RenderError(f"描画に失敗しました: {e}") from e

  def release(self) -> None:
    if self._released:
      return
    self._released = True

    for obj in [
      self.vaoLine, self.vaoFace, self.vaoBlur, self.vaoComp,
      self.quadVbo, self.fullVbo, self.instVbo,
      self.progLine, self.progFace, self.progBlur, self.progComp,
      self.baseTex, self.overFbo, self.overTex,
      *self.blurFbo, *self.blurTex,
      self.outFbo, self.outTex,
    ]:
      if obj is not None:
        try:
          obj.release()
        except Exception:
          pass

    self.vaoLine = None
    self.vaoFace = None
    self.vaoBlur = None
    self.vaoComp = None
    self.quadVbo = None
    self.fullVbo = None
    self.instVbo = None
    self.progLine = None
    self.progFace = None
    self.progBlur = None
    self.progComp = None
    self.baseTex = None
    self.overFbo = None
    self.overTex = None
    self.blurFbo = []
    self.blurTex = []
    self.outFbo = None
    self.outTex = None

    if self.ctx is not None:
      try:
        self.ctx.release()
      except Exception:
        pass
      self.ctx = None

  def __enter__(self) -> ModernGLRenderer:
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.release()


Renderer = ModernGLRenderer
