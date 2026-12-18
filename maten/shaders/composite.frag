#version 330
uniform sampler2D uBase;
uniform sampler2D uOver;
uniform sampler2D uGlow;
uniform vec2 uRes;
uniform float uBaseGain;
uniform float uLineGain;
uniform float uGlowGain;
uniform float uCover;
uniform float uLighten;
uniform float uZoom;
uniform float uVignette;
uniform float uContrast;
uniform float uSaturation;
uniform float uCoolShadows;
uniform float uWarmHighlights;
uniform float uGrain;
uniform float uAberration;
uniform float uExposure;
uniform float uSharpen;
uniform float uFade;
uniform float uTime;

in vec2 vUv;
out vec4 fColor;

const float VIGNETTE_OUTER = 0.90;
const float VIGNETTE_INNER = 0.25;
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
const vec3 COOL = vec3(-0.5, 0.1, 0.6);
const vec3 WARM = vec3(0.6, 0.2, -0.4);

vec3 acesTonemap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hashNoise(vec2 p) {
  return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

vec3 plainBase(vec2 uv) {
  return texture(uBase, vec2(uv.x, 1.0 - uv.y)).rgb;
}

vec3 sampleBase(vec2 uv, vec2 shift) {
  return vec3(
    texture(uBase, vec2(uv.x + shift.x, 1.0 - (uv.y + shift.y))).r,
    texture(uBase, vec2(uv.x, 1.0 - uv.y)).g,
    texture(uBase, vec2(uv.x - shift.x, 1.0 - (uv.y - shift.y))).b);
}

void main() {
  vec2 uv = (vUv - 0.5) / max(1.0 + uZoom, 0.1) + 0.5;
  vec2 radial = (vUv - 0.5) * 2.0;
  vec2 shift = radial * (uAberration / uRes) * dot(radial, radial);

  vec3 base = sampleBase(uv, shift);
  if (uSharpen > 0.0) {
    vec2 px = 1.0 / uRes;
    vec3 soft = 0.25 * (plainBase(uv + vec2(px.x, 0.0)) + plainBase(uv - vec2(px.x, 0.0))
                      + plainBase(uv + vec2(0.0, px.y)) + plainBase(uv - vec2(0.0, px.y)));
    base += uSharpen * (base - soft);
  }
  base *= uBaseGain;
  vec4 over = texture(uOver, uv);
  vec3 glow = texture(uGlow, uv).rgb;

  vec3 layer = over.rgb * uLineGain;
  float cov = clamp(over.a, 0.0, 1.0) * uCover;
  vec3 c = mix(base * (1.0 - cov) + layer, max(base, layer), uLighten);
  c += glow * uGlowGain;
  c *= 1.0 + uExposure;

  // ACES Filmic トーンマッピングで線形 HDR から自然に圧縮
  c = acesTonemap(max(c, vec3(0.0)) * 0.85);

  c = (c - 0.5) * uContrast + 0.5;
  float l = dot(max(c, 0.0), LUMA);
  c = mix(vec3(l), c, uSaturation);
  c += uCoolShadows * COOL * (1.0 - smoothstep(0.0, 0.45, l));
  c += uWarmHighlights * WARM * smoothstep(0.35, 1.0, l);

  float r = length(vUv - 0.5);
  c *= mix(1.0, smoothstep(VIGNETTE_OUTER, VIGNETTE_INNER, r), uVignette);

  float noise = hashNoise(vUv * uRes + vec2(uTime * 37.0, uTime * 17.0)) - 0.5;
  c += noise * uGrain * (1.0 - 0.6 * clamp(l, 0.0, 1.0));
  fColor = vec4(clamp(c * clamp(uFade, 0.0, 1.0), 0.0, 1.0), 1.0);
}
