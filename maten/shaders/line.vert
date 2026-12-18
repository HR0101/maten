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

  float along = inCorner.x * len + (inCorner.x * 2.0 - 1.0) * halfWidth;
  vec2 pos = iP0 + tangent * along + normal * (inCorner.y * halfWidth);

  vUv = inCorner;
  vColor = iColor;
  vAlpha = iAlpha;
  vFade = iFade;
  gl_Position = vec4(pos.x / uRes.x * 2.0 - 1.0, 1.0 - pos.y / uRes.y * 2.0, 0.0, 1.0);
}
