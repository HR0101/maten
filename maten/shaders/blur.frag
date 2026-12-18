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
