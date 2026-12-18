#version 330
uniform sampler2D uBase;
uniform vec2 uRes;
uniform float uSmear;
uniform float uSmearBoost;
uniform float uTipFade;
uniform float uFeather;
uniform float uOutlineWidth;
uniform float uOutlineGain;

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
  float edge = min(min(acrossPx, vBandPx - acrossPx), (1.0 - vUv.x) * vLenPx);
  float feather = uFeather > 0.0 ? smoothstep(0.0, uFeather, edge) : step(0.0, edge);

  vec3 src = texture(uBase, vSrc / uRes).rgb * uSmearBoost;
  vec3 color = mix(vColor, src, uSmear);
  if (uOutlineWidth > 0.0) {
    float rim = 1.0 - smoothstep(uOutlineWidth, uOutlineWidth + 1.0, edge);
    color *= mix(1.0, uOutlineGain, rim);
  }

  float a = clamp(taper * feather * vAlpha, 0.0, 1.0);
  fColor = vec4(color * a, a);
}
