/**
 * HalfSecond Studio — Custom GLSL ES 3.00 Shader Library
 *
 * Includes 11 hand-crafted shader programs:
 *  1. backdrop         — Deep volumetric acoustic nebula + subtle perspective radar rings
 *  2. pbr              — Cook-Torrance GGX PBR + micro-grid normal modulation + rim glow
 *  3. glassLens        — Holographic refractive 500 ms recovery lens with scanlines
 *  4. waveformRibbon   — Dynamic 3D audio ribbon with amber packet-loss void cutouts
 *  5. instancedBar     — GPU-instanced 3D spectrogram & evaluation bar towers
 *  6. particles        — Soft bokeh acoustic stardust + burst recovery/harm emitter
 *  7. arcBeam          — Flowing animated energy arcs (Transformer attention / transport)
 *  8. holoLine         — Crisp luminous wireframe edges, ticks, and coordinate axes
 *  9. billboard        — Camera-facing crisp text/value/icon canvas sprite
 * 10. pick             — Offscreen integer color-ID GPU picking buffer
 * 11. bloomExtract + gaussianBlur + composite (ACES Filmic HDR tone mapping + vignette)
 */

const FULLSCREEN_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

export const SHADER_SOURCES = {
  backdrop: {
    vert: FULLSCREEN_VERT,
    frag: `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform float uTime;
uniform vec2 uResolution;
uniform vec3 uColorA;
uniform vec3 uColorB;
uniform vec3 uAccent;
uniform vec2 uMouse;
uniform float uEnergy;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p = rot * p * 2.03 + vec2(0.11, -0.07);
    a *= 0.5;
  }
  return v;
}

void main() {
  vec2 aspect = vec2(uResolution.x / max(uResolution.y, 1.0), 1.0);
  vec2 p = (vUv - 0.5) * aspect;
  vec2 m = (uMouse - 0.5) * aspect * 0.28;

  // Deep radial slate-to-obsidian gradient
  float dist = length(p - m * 0.4);
  vec3 col = mix(uColorB, uColorA, smoothstep(0.0, 1.15, dist));

  // Volumetric drifting acoustic haze
  float n1 = fbm(p * 1.9 + vec2(uTime * 0.03, -uTime * 0.015) + m * 0.5);
  float n2 = fbm(p * 3.4 - vec2(uTime * 0.02, uTime * 0.025));
  float mist = smoothstep(0.32, 0.86, n1 * 0.68 + n2 * 0.32);
  col += uAccent * mist * (0.09 + 0.05 * uEnergy);

  // Subtle concentric sonar rings centered near lower horizon
  vec2 sonarCenter = vec2(0.0, -0.18) + m * 0.2;
  float r = length(p - sonarCenter);
  float rings = abs(sin(r * 16.0 - uTime * 0.55));
  float ringMask = smoothstep(0.985, 1.0, rings) * exp(-r * 1.9);
  col += uAccent * ringMask * 0.14;

  // Delicate upper-left and lower-right atmospheric glow lobes
  float glow1 = exp(-length(p - vec2(-0.55, 0.38)) * 2.2);
  float glow2 = exp(-length(p - vec2(0.58, -0.32)) * 2.4);
  col += vec3(0.0, 0.35, 0.32) * glow1 * 0.12;
  col += vec3(0.48, 0.28, 0.04) * glow2 * 0.08;

  // Soft horizon sheen
  float horizon = exp(-abs(vUv.y - 0.36) * 8.0);
  col += uAccent * horizon * 0.06;

  fragColor = vec4(col, 1.0);
}
`,
  },

  pbr: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;

uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat3 uNormalMatrix;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUv;

void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vNormal = normalize(uNormalMatrix * aNormal);
  vUv = aUv;
  gl_Position = uViewProj * wp;
}
`,
    frag: `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUv;
out vec4 fragColor;

uniform vec3 uCamPos;
uniform vec3 uBaseColor;
uniform vec3 uEmissive;
uniform float uEmissiveStrength;
uniform float uMetallic;
uniform float uRoughness;
uniform float uOpacity;
uniform float uGridStrength;
uniform float uRimStrength;
uniform vec3 uRimColor;
uniform float uTime;
uniform float uHighlight;

uniform vec3 uLightPos0;
uniform vec3 uLightColor0;
uniform vec3 uLightPos1;
uniform vec3 uLightColor1;
uniform vec3 uKeyDir;
uniform vec3 uKeyColor;

const float PI = 3.14159265359;

float distGGX(vec3 N, vec3 H, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float NdotH = max(dot(N, H), 0.0);
  float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
  return a2 / max(PI * denom * denom, 0.0001);
}

float geomSchlick(float NdotV, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float geomSmith(vec3 N, vec3 V, vec3 L, float roughness) {
  return geomSchlick(max(dot(N, V), 0.0), roughness) *
         geomSchlick(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 shadeLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, vec3 F0, float metal, float rough) {
  vec3 H = normalize(V + L);
  float D = distGGX(N, H, rough);
  float G = geomSmith(N, V, L, rough);
  vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
  vec3 num = D * G * F;
  float denom = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
  vec3 spec = num / denom;
  vec3 kD = (vec3(1.0) - F) * (1.0 - metal);
  float NdotL = max(dot(N, L), 0.0);
  return (kD * albedo / PI + spec) * radiance * NdotL;
}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorldPos);
  float rough = clamp(uRoughness, 0.06, 0.98);
  vec3 F0 = mix(vec3(0.04), uBaseColor, uMetallic);

  // Key directional light
  vec3 Lo = shadeLight(N, V, normalize(uKeyDir), uKeyColor, uBaseColor, F0, uMetallic, rough);

  // Point light 0 (Mint repair glow)
  vec3 l0 = uLightPos0 - vWorldPos;
  float d0 = length(l0);
  float att0 = 1.0 / (1.0 + 0.04 * d0 + 0.015 * d0 * d0);
  Lo += shadeLight(N, V, l0 / max(d0, 0.001), uLightColor0 * att0, uBaseColor, F0, uMetallic, rough);

  // Point light 1 (Amber packet loss glow)
  vec3 l1 = uLightPos1 - vWorldPos;
  float d1 = length(l1);
  float att1 = 1.0 / (1.0 + 0.04 * d1 + 0.015 * d1 * d1);
  Lo += shadeLight(N, V, l1 / max(d1, 0.001), uLightColor1 * att1, uBaseColor, F0, uMetallic, rough);

  // Hemisphere ambient
  float hemi = N.y * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.03, 0.06, 0.09), vec3(0.10, 0.22, 0.26), hemi) * uBaseColor;

  // Optional crisp architectural micro-grid etched onto surface
  float gridLine = 0.0;
  if (uGridStrength > 0.001) {
    vec2 g = abs(fract(vUv * 12.0 - 0.5) - 0.5) / max(fwidth(vUv * 12.0), vec2(0.001));
    gridLine = (1.0 - min(min(g.x, g.y), 1.0)) * uGridStrength;
  }

  // Fresnel rim glow
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float rim = pow(1.0 - ndv, 3.0) * (uRimStrength + uHighlight * 0.9);
  vec3 rimCol = uRimColor * rim;

  // Subtle traveling scan shimmer on highlighted nodes
  float scan = 0.0;
  if (uHighlight > 0.05) {
    scan = pow(max(0.0, sin(vWorldPos.y * 6.0 - uTime * 5.0)), 10.0) * uHighlight * 0.28;
  }

  vec3 color = ambient + Lo + uEmissive * uEmissiveStrength + rimCol + uRimColor * (gridLine + scan);

  // Soft distance fog fading into obsidian void
  float distCam = length(uCamPos - vWorldPos);
  float fog = smoothstep(26.0, 72.0, distCam);
  color = mix(color, vec3(0.024, 0.066, 0.094), fog);

  fragColor = vec4(color, uOpacity);
}
`,
  },

  glassLens: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;

uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat3 uNormalMatrix;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUv;

void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vNormal = normalize(uNormalMatrix * aNormal);
  vUv = aUv;
  gl_Position = uViewProj * wp;
}
`,
    frag: `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUv;
out vec4 fragColor;

uniform vec3 uCamPos;
uniform vec3 uTint;
uniform float uTime;
uniform float uOpacity;
uniform float uPulse;

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorldPos);
  float fresnel = pow(1.0 - abs(dot(N, V)), 2.4);

  // Precision holographic scanlines
  float scan = 0.5 + 0.5 * sin(vWorldPos.y * 28.0 - uTime * 4.5);
  float fine = smoothstep(0.92, 1.0, sin(vUv.x * 64.0));

  // Precision corner L-brackets (keeps text behind the lens razor-sharp)
  vec2 edge = abs(vUv - 0.5) * 2.0;
  float borderX = smoothstep(0.935, 0.995, edge.x);
  float borderY = smoothstep(0.935, 0.995, edge.y);
  float cornerMask = step(0.68, edge.x) * step(0.68, edge.y);
  float bracket = max(borderX, borderY) * cornerMask;
  float hairline = max(smoothstep(0.975, 0.998, edge.x), smoothstep(0.975, 0.998, edge.y)) * 0.35;

  vec3 col = uTint * (0.28 + 0.55 * fresnel + 0.14 * scan + 0.85 * bracket + hairline + 0.10 * fine);
  col += vec3(0.92, 1.0, 0.98) * bracket * 0.25 * (0.85 + 0.15 * uPulse);
  float alpha = clamp((uOpacity * 0.65 + fresnel * 0.24 + bracket * 0.55 + hairline * 0.32) * (0.90 + 0.10 * uPulse), 0.03, 0.78);
  fragColor = vec4(col, alpha);
}
`,
  },

  waveformRibbon: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;

uniform mat4 uModel;
uniform mat4 uViewProj;
uniform float uTime;
uniform float uAmplitude;
uniform float uFreq;
uniform float uSeed;
uniform float uLiveEnergy;
uniform float uSamples[64];
uniform float uLossMask[64];

out vec2 vUv;
out float vLoss;
out float vAmp;
out vec3 vWorldPos;

float sampleArr(float arr[64], float t) {
  float idx = clamp(t, 0.0, 1.0) * 63.0;
  int i0 = int(floor(idx));
  int i1 = min(i0 + 1, 63);
  float f = fract(idx);
  return mix(arr[i0], arr[i1], f);
}

void main() {
  vUv = aUv;
  float loss = sampleArr(uLossMask, aUv.x);
  float env = sampleArr(uSamples, aUv.x);
  vLoss = loss;

  float harmonic = sin(aUv.x * uFreq + uTime * 3.1 + uSeed) * 0.65
                 + sin(aUv.x * uFreq * 2.17 - uTime * 4.7 + uSeed * 1.3) * 0.35;
  float widthFactor = (aUv.y - 0.5) * 2.0; // -1..+1 across ribbon height
  float waveH = (env * (0.8 + uLiveEnergy * 0.65) + 0.05) * (0.55 + 0.45 * harmonic);

  // Drop erased packet-loss frames down into flat fracture scars
  float intact = 1.0 - smoothstep(0.12, 0.72, loss);
  float disp = mix(0.06, waveH * uAmplitude, intact);
  vAmp = env * intact;

  vec3 pos = aPos;
  pos.y += widthFactor * disp;
  pos.z += sin(aUv.x * 10.0 + uTime * 1.4 + uSeed) * 0.08 * intact;

  vec4 wp = uModel * vec4(pos, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = uViewProj * wp;
}
`,
    frag: `#version 300 es
precision highp float;
in vec2 vUv;
in float vLoss;
in float vAmp;
in vec3 vWorldPos;
out vec4 fragColor;

uniform vec3 uColorIntact;
uniform vec3 uColorPeak;
uniform vec3 uColorLoss;
uniform float uTime;
uniform float uOpacity;
uniform float uWindowLo;
uniform float uWindowHi;
uniform vec3 uWindowColor;

void main() {
  float center = 1.0 - abs(vUv.y - 0.5) * 2.0;
  float core = smoothstep(0.0, 0.85, center);

  // Base intact waveform gradient
  vec3 col = mix(uColorIntact, uColorPeak, smoothstep(0.18, 0.82, vAmp));

  // Amber fractured packet-loss cutout with warning dashed bars
  float lossFactor = smoothstep(0.18, 0.72, vLoss);
  float dash = step(0.45, fract(vUv.x * 84.0 - uTime * 2.0));
  vec3 lossCol = uColorLoss * (0.9 + 0.7 * dash);
  col = mix(col, lossCol, lossFactor);

  // Highlight active 500 ms recovery lens span
  float inWin = step(uWindowLo, vUv.x) * step(vUv.x, uWindowHi);
  float winEdge = smoothstep(0.015, 0.0, abs(vUv.x - uWindowLo))
                + smoothstep(0.015, 0.0, abs(vUv.x - uWindowHi));
  col = mix(col, uWindowColor * 1.45, inWin * 0.38);
  col += uWindowColor * clamp(winEdge, 0.0, 1.0) * 1.3;

  // Fine bright ridge line through center
  col += vec3(1.0) * pow(center, 6.0) * (0.28 + 0.5 * vAmp);

  float alpha = clamp(core * uOpacity * (lossFactor > 0.5 ? 0.55 + 0.45 * dash : 1.0), 0.0, 1.0);
  fragColor = vec4(col, alpha);
}
`,
  },

  instancedBar: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aInstPos;
layout(location = 3) in vec3 aInstScale;
layout(location = 4) in vec4 aInstColor; // rgb + emissive boost

uniform mat4 uViewProj;
uniform float uTime;

out vec3 vNormal;
out vec4 vColor;
out vec3 vLocalPos;
out vec3 vWorldPos;

void main() {
  vec3 scaled = aPos * aInstScale;
  vec3 wp = scaled + aInstPos;
  vNormal = normalize(aNormal);
  vColor = aInstColor;
  vLocalPos = aPos + 0.5; // 0..1 height along bar
  vWorldPos = wp;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`,
    frag: `#version 300 es
precision highp float;
in vec3 vNormal;
in vec4 vColor;
in vec3 vLocalPos;
in vec3 vWorldPos;
out vec4 fragColor;

uniform vec3 uCamPos;
uniform vec3 uKeyDir;

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorldPos);
  float diff = max(dot(N, normalize(uKeyDir)), 0.0) * 0.65 + 0.35;
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.5;

  // Vertical illumination ramp: brighter near top crest
  float crest = smoothstep(0.0, 1.0, vLocalPos.y);
  vec3 base = vColor.rgb * (0.45 + 0.85 * crest) * diff;
  vec3 glow = vColor.rgb * (vColor.a * crest * 0.85 + rim * 0.45);
  float capHighlight = smoothstep(0.92, 0.99, vLocalPos.y) * 0.45;
  vec3 col = base + glow + vColor.rgb * capHighlight;

  fragColor = vec4(col, 0.94);
}
`,
  },

  particles: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aSize;
layout(location = 3) in float aPhase;
layout(location = 4) in float aAlpha;

uniform mat4 uViewProj;
uniform float uTime;
uniform float uPixelRatio;
uniform float uDrift;

out vec3 vColor;
out float vAlpha;

void main() {
  vec3 p = aPos;
  p.y += sin(uTime * 0.65 + aPhase) * 0.24 * uDrift;
  p.x += cos(uTime * 0.42 + aPhase * 1.3) * 0.16 * uDrift;
  vec4 mvPos = uViewProj * vec4(p, 1.0);
  gl_Position = mvPos;
  float dist = max(mvPos.w, 1.0);
  gl_PointSize = clamp(aSize * uPixelRatio * (18.0 / dist), 1.5, 42.0);
  vColor = aColor;
  vAlpha = aAlpha * (0.65 + 0.35 * sin(uTime * 1.8 + aPhase * 2.0));
}
`,
    frag: `#version 300 es
precision highp float;
in vec3 vColor;
in float vAlpha;
out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord - 0.5;
  float d = length(c);
  if (d > 0.5) discard;
  float soft = pow(max(0.0, 1.0 - d * 2.0), 2.1);
  float core = smoothstep(0.24, 0.0, d);
  vec3 col = vColor * (0.9 + core * 1.4);
  fragColor = vec4(col, soft * vAlpha);
}
`,
  },

  arcBeam: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;

uniform mat4 uModel;
uniform mat4 uViewProj;

out vec2 vUv;
out vec3 vNormal;

void main() {
  vUv = aUv;
  vNormal = aNormal;
  gl_Position = uViewProj * uModel * vec4(aPos, 1.0);
}
`,
    frag: `#version 300 es
precision highp float;
in vec2 vUv;
in vec3 vNormal;
out vec4 fragColor;

uniform vec3 uColor;
uniform float uTime;
uniform float uSpeed;
uniform float uStrength;
uniform float uOpacity;

void main() {
  float pulse1 = pow(max(0.0, sin((vUv.x - uTime * uSpeed) * 18.0)), 6.0);
  float pulse2 = pow(max(0.0, sin((vUv.x - uTime * uSpeed * 0.65) * 9.0 + 1.7)), 4.0);
  float endFade = smoothstep(0.0, 0.08, vUv.x) * smoothstep(1.0, 0.92, vUv.x);
  vec3 col = uColor * (0.35 + uStrength * (pulse1 * 1.8 + pulse2 * 0.7));
  float alpha = clamp((0.2 + pulse1 * 0.8 + pulse2 * 0.25) * endFade * uOpacity, 0.0, 1.0);
  fragColor = vec4(col, alpha);
}
`,
  },

  holoLine: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

uniform mat4 uModel;
uniform mat4 uViewProj;

out vec3 vColor;
out vec3 vWorldPos;

void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vColor = aColor;
  gl_Position = uViewProj * wp;
}
`,
    frag: `#version 300 es
precision highp float;
in vec3 vColor;
in vec3 vWorldPos;
out vec4 fragColor;

uniform float uOpacity;
uniform vec3 uCamPos;
uniform float uFadeDist;

void main() {
  float d = length(vWorldPos - uCamPos);
  float fade = uFadeDist > 0.0 ? clamp(1.0 - smoothstep(uFadeDist * 0.35, uFadeDist, d), 0.0, 1.0) : 1.0;
  fragColor = vec4(vColor, uOpacity * fade);
}
`,
  },

  billboard: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;

uniform mat4 uViewProj;
uniform vec3 uCenter;
uniform vec2 uSize;
uniform vec3 uCamRight;
uniform vec3 uCamUp;

out vec2 vUv;

void main() {
  vUv = aUv;
  vec3 wp = uCenter + uCamRight * (aPos.x * uSize.x) + uCamUp * (aPos.y * uSize.y);
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`,
    frag: `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uTex;
uniform float uOpacity;
uniform vec3 uTint;

void main() {
  vec4 t = texture(uTex, vUv);
  if (t.a < 0.02) discard;
  fragColor = vec4(t.rgb * uTint, t.a * uOpacity);
}
`,
  },

  pick: {
    vert: `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform mat4 uModel;
uniform mat4 uViewProj;
void main() {
  gl_Position = uViewProj * uModel * vec4(aPos, 1.0);
}
`,
    frag: `#version 300 es
precision highp float;
uniform vec3 uPickColor;
out vec4 fragColor;
void main() {
  fragColor = vec4(uPickColor, 1.0);
}
`,
  },

  bloomExtract: {
    vert: FULLSCREEN_VERT,
    frag: `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uSceneTex;
uniform float uThreshold;

void main() {
  vec3 c = texture(uSceneTex, vUv).rgb;
  float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float soft = clamp((luma - uThreshold) / max(1.0 - uThreshold, 0.001), 0.0, 1.0);
  fragColor = vec4(c * soft * soft, 1.0);
}
`,
  },

  gaussianBlur: {
    vert: FULLSCREEN_VERT,
    frag: `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uDir;

void main() {
  float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
  vec3 res = texture(uTex, vUv).rgb * w[0];
  for (int i = 1; i < 5; i++) {
    vec2 off = uDir * float(i);
    res += texture(uTex, vUv + off).rgb * w[i];
    res += texture(uTex, vUv - off).rgb * w[i];
  }
  fragColor = vec4(res, 1.0);
}
`,
  },

  composite: {
    vert: FULLSCREEN_VERT,
    frag: `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSceneTex;
uniform sampler2D uBloomTex;
uniform float uBloomStrength;
uniform float uExposure;
uniform float uVignette;
uniform float uTime;

vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  vec3 sceneCol = texture(uSceneTex, vUv).rgb;
  vec3 bloomCol = texture(uBloomTex, vUv).rgb;
  vec3 hdr = (sceneCol + bloomCol * uBloomStrength) * uExposure;
  vec3 col = acesToneMap(hdr);

  // Subtle chromatic edge sheen
  vec2 centered = vUv - 0.5;
  float vig = 1.0 - dot(centered, centered) * uVignette;
  col *= clamp(vig, 0.35, 1.0);

  // Whisper-quiet film grain preventing dark banding
  float grain = fract(sin(dot(vUv * (uTime * 17.0 + 131.0), vec2(12.9898, 78.233))) * 43758.5453);
  col += (grain - 0.5) * 0.009;

  // Gamma encode to sRGB
  col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
  fragColor = vec4(col, 1.0);
}
`,
  },
};
