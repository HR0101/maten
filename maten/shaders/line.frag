#version 330
in vec2 vUv;
in vec3 vColor;
in float vAlpha;
in float vFade;

out vec4 fColor;

const float CORE_START = 0.30;
const float TAPER_POWER = 1.4;

void main() {
  float core = 1.0 - smoothstep(CORE_START, 1.0, abs(vUv.y));
  float along = clamp(vUv.x, 0.0, 1.0);
  float taper = mix(1.0, pow(1.0 - along, TAPER_POWER), vFade);
  float a = clamp(core * taper * vAlpha, 0.0, 1.0);
  fColor = vec4(vColor * a, a);
}
