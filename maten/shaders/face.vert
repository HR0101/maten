#version 330
uniform vec2 uRes;
uniform float uInset;

in vec2 inCorner;
in vec2 iAnchor;
in vec2 iTip;
in vec2 iBand;
in float iDepth;
in float iAlpha;
in vec3 iColor;

out vec2 vUv;
out vec2 vSrc;
out float vBandPx;
out float vLenPx;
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

  vec2 pos = iAnchor + dir * (inCorner.x * len) + normal * across;
  vSrc = iAnchor - dir * (uInset + inCorner.x * iDepth) + normal * across;

  vUv = vec2(inCorner.x, t);
  vBandPx = abs(iBand.y - iBand.x);
  vLenPx = len;
  vAlpha = iAlpha;
  vColor = iColor;
  gl_Position = vec4(pos.x / uRes.x * 2.0 - 1.0, 1.0 - pos.y / uRes.y * 2.0, 0.0, 1.0);
}
