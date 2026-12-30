/**
 * Jump-Flooding Euclidean SDF + Hierarchical Radiance Cascades 2D Global Illumination
 * (Deterministic CPU SoA Reference Kernel + WebGL2 1,024-Direction Multi-Pass GPU Pipeline).
 */
import { MAT_OCCLUDER, MAT_PRISM } from './fluid.js';
export function computeCascadeIntervals(numCascades, base = 2.0) {
    return Array.from({ length: numCascades }, (_, c) => ({
        level: c, tStart: c === 0 ? 0 : (base * ((1 << (2 * c)) - 1)) / 3, tEnd: (base * ((1 << (2 * (c + 1))) - 1)) / 3,
        angularRays: 4 << (2 * c), probeStride: 1 << c,
    }));
}
export function buildJumpFloodSDF(material, width, height) {
    const N = width * height, maxDim = Math.max(width, height), sdf = new Float32Array(N);
    let sx = new Int32Array(N).fill(-1), sy = new Int32Array(N).fill(-1), nx = new Int32Array(N), ny = new Int32Array(N), any = false;
    for (let i = 0; i < N; i++)
        if (material[i] === MAT_OCCLUDER) {
            sx[i] = i % width;
            sy[i] = (i / width) | 0;
            any = true;
        }
    if (!any)
        return sdf.fill(maxDim * 2);
    let step = 1;
    while (step * 2 < maxDim)
        step <<= 1;
    const steps = [1];
    for (let s = step; s >= 1; s >>= 1)
        steps.push(s);
    steps.push(2, 1);
    for (const k of steps) {
        for (let y = 0; y < height; y++) {
            const row = y * width;
            for (let x = 0; x < width; x++) {
                const idx = row + x;
                let bx = sx[idx], by = sy[idx], bd2 = bx >= 0 ? (x - bx) * (x - bx) + (y - by) * (y - by) : 1e9;
                for (let oy = -k; oy <= k; oy += k) {
                    const qy = y + oy;
                    if (qy < 0 || qy >= height)
                        continue;
                    const qRow = qy * width;
                    for (let ox = -k; ox <= k; ox += k) {
                        if (!ox && !oy)
                            continue;
                        const qx = x + ox;
                        if (qx < 0 || qx >= width)
                            continue;
                        const cx = sx[qRow + qx];
                        if (cx < 0)
                            continue;
                        const cy = sy[qRow + qx], d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
                        if (d2 < bd2) {
                            bd2 = d2;
                            bx = cx;
                            by = cy;
                        }
                    }
                }
                nx[idx] = bx;
                ny[idx] = by;
            }
        }
        [sx, nx] = [nx, sx];
        [sy, ny] = [ny, sy];
    }
    for (let i = 0; i < N; i++)
        sdf[i] = sx[i] < 0 ? maxDim * 2 : Math.hypot((i % width) - sx[i], ((i / width) | 0) - sy[i]);
    return sdf;
}
const trigCache = new Map();
function getTrigLut(dirs) {
    let lut = trigCache.get(dirs);
    if (!lut) {
        const cos = new Float32Array(dirs), sin = new Float32Array(dirs), step = (Math.PI * 2) / dirs;
        for (let d = 0; d < dirs; d++) {
            cos[d] = Math.cos((d + 0.5) * step);
            sin[d] = Math.sin((d + 0.5) * step);
        }
        lut = { cos, sin };
        trigCache.set(dirs, lut);
    }
    return lut;
}
export function solveRadianceCascadesCPU(emitRGB, material, width, height, numCascades = 4, baseRayLength = 1.75) {
    const intervals = computeCascadeIntervals(numCascades, baseRayLength);
    const sdf = buildJumpFloodSDF(material, width, height);
    let upper = null, uPW = 0, uPH = 0, uDirs = 0;
    for (let c = numCascades - 1; c >= 0; c--) {
        const info = intervals[c], stride = info.probeStride, dirs = info.angularRays;
        const pW = Math.max(1, Math.ceil(width / stride)), pH = Math.max(1, Math.ceil(height / stride));
        const cur = new Float32Array(pW * pH * dirs * 4);
        const { cos, sin } = getTrigLut(dirs);
        const maxStep = Math.max(1.0, (info.tEnd - info.tStart) / 8);
        for (let py = 0; py < pH; py++) {
            const oy = Math.min(height - 0.5, (py + 0.5) * stride);
            for (let px = 0; px < pW; px++) {
                const ox = Math.min(width - 0.5, (px + 0.5) * stride);
                const pBase = (py * pW + px) * dirs * 4;
                for (let d = 0; d < dirs; d++) {
                    const rdx = cos[d], rdy = sin[d];
                    let t = info.tStart, rR = 0, rG = 0, rB = 0, trans = 1;
                    while (t < info.tEnd) {
                        const sx = ox + rdx * t, sy = oy + rdy * t;
                        if (sx < 0 || sx >= width || sy < 0 || sy >= height)
                            break;
                        const cell = (sy | 0) * width + (sx | 0), m = material[cell];
                        if (m === MAT_OCCLUDER) {
                            trans = 0;
                            break;
                        }
                        const dt = Math.min(info.tEnd - t, Math.max(0.9, Math.min(maxStep, sdf[cell] * 0.78)));
                        const e3 = cell * 3, er = emitRGB[e3], eg = emitRGB[e3 + 1], eb = emitRGB[e3 + 2];
                        const lum = er + eg + eb, x = (0.006 + lum * 0.008) * dt;
                        // Fast 2nd-order Pade exp(-x) = 1 / (1 + x + 0.5*x^2) strictly in (0, 1]
                        const stepT = 1 / (1 + x + 0.5 * x * x);
                        if (lum > 0) {
                            const w = trans * (1 - stepT) * 0.55;
                            rR += er * w;
                            rG += eg * w;
                            rB += eb * w;
                        }
                        trans *= m === MAT_PRISM ? stepT * 0.96 : stepT;
                        t += dt;
                    }
                    if (trans > 0.001 && upper !== null) {
                        const uS = stride * 2;
                        const ux = Math.max(0, Math.min(uPW - 1.0001, ox / uS - 0.5));
                        const uy = Math.max(0, Math.min(uPH - 1.0001, oy / uS - 0.5));
                        const x0 = ux | 0, y0 = uy | 0, x1 = Math.min(uPW - 1, x0 + 1), y1 = Math.min(uPH - 1, y0 + 1);
                        const fx = ux - x0, fy = uy - y0;
                        const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
                        const b00 = (y0 * uPW + x0) * uDirs * 4, b10 = (y0 * uPW + x1) * uDirs * 4;
                        const b01 = (y1 * uPW + x0) * uDirs * 4, b11 = (y1 * uPW + x1) * uDirs * 4;
                        let mr = 0, mg = 0, mb = 0;
                        for (let k = 0; k < 4; k++) {
                            const s4 = (d * 4 + k) * 4;
                            mr += w00 * upper[b00 + s4] + w10 * upper[b10 + s4] + w01 * upper[b01 + s4] + w11 * upper[b11 + s4];
                            mg += w00 * upper[b00 + s4 + 1] + w10 * upper[b10 + s4 + 1] + w01 * upper[b01 + s4 + 1] + w11 * upper[b11 + s4 + 1];
                            mb += w00 * upper[b00 + s4 + 2] + w10 * upper[b10 + s4 + 2] + w01 * upper[b01 + s4 + 2] + w11 * upper[b11 + s4 + 2];
                        }
                        const ts = trans * 0.25;
                        rR += mr * ts;
                        rG += mg * ts;
                        rB += mb * ts;
                    }
                    const o4 = pBase + d * 4;
                    cur[o4] = Math.max(0, rR);
                    cur[o4 + 1] = Math.max(0, rG);
                    cur[o4 + 2] = Math.max(0, rB);
                    cur[o4 + 3] = trans;
                }
            }
        }
        upper = cur;
        uPW = pW;
        uPH = pH;
        uDirs = dirs;
    }
    const out = new Float32Array(width * height * 3), c0 = upper;
    for (let i = 0, n = width * height; i < n; i++) {
        if (material[i] === MAT_OCCLUDER)
            continue;
        const b = i * 16, o = i * 3;
        out[o] = (c0[b] + c0[b + 4] + c0[b + 8] + c0[b + 12]) * 0.25;
        out[o + 1] = (c0[b + 1] + c0[b + 5] + c0[b + 9] + c0[b + 13]) * 0.25;
        out[o + 2] = (c0[b + 2] + c0[b + 6] + c0[b + 10] + c0[b + 14]) * 0.25;
    }
    return out;
}
export function solveNaiveRaymarchGI(emitRGB, material, width, height, numRays = 256, maxDist = 140) {
    const out = new Float32Array(width * height * 3), inv = 1 / numRays;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const idx = y * width + x;
            if (material[idx] === MAT_OCCLUDER)
                continue;
            let sr = 0, sg = 0, sb = 0;
            for (let r = 0; r < numRays; r++) {
                const a = ((r + 0.5) / numRays) * Math.PI * 2, dx = Math.cos(a), dy = Math.sin(a);
                let trans = 1;
                for (let t = 1; t < maxDist; t++) {
                    const sx = (x + 0.5 + dx * t) | 0, sy = (y + 0.5 + dy * t) | 0;
                    if (sx < 0 || sx >= width || sy < 0 || sy >= height)
                        break;
                    const c = sy * width + sx;
                    if (material[c] === MAT_OCCLUDER)
                        break;
                    const e3 = c * 3, lum = emitRGB[e3] + emitRGB[e3 + 1] + emitRGB[e3 + 2];
                    const stepT = Math.exp(-(0.006 + lum * 0.008));
                    const w = trans * (1 - stepT) * 0.55;
                    sr += emitRGB[e3] * w;
                    sg += emitRGB[e3 + 1] * w;
                    sb += emitRGB[e3 + 2] * w;
                    trans *= material[c] === MAT_PRISM ? stepT * 0.96 : stepT;
                }
            }
            const o = idx * 3;
            out[o] = sr * inv;
            out[o + 1] = sg * inv;
            out[o + 2] = sb * inv;
        }
    }
    return out;
}
// ============================================================================
// WebGL2 GLSL ES 3.00 Multi-Pass Radiance Cascades Pipeline
// ============================================================================
const GLSL_HEAD = `#version 300 es
precision highp float;
ivec2 unpackCoord(vec4 p) {
  ivec4 b = ivec4(round(p * 255.0));
  return ivec2(b.x | ((b.z & 15) << 8), b.y | ((b.z >> 4) << 8));
}
`;
export const RADIANCE_SHADERS = {
    vertex: `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`,
    jfaSeed: `#version 300 es
precision highp float;
uniform sampler2D uScene; uniform float uTargetAlphaMin, uTargetAlphaMax; out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy); float a = texelFetch(uScene, p, 0).a;
  fragColor = (a >= uTargetAlphaMin && a <= uTargetAlphaMax)
    ? vec4(float(p.x & 255), float(p.y & 255), float(((p.x >> 8) & 15) | (((p.y >> 8) & 15) << 4)), 255.0) / 255.0 : vec4(0.0);
}`,
    jfaStep: `${GLSL_HEAD}
uniform sampler2D uPrevJfa; uniform ivec2 uGridSize; uniform int uStep; out vec4 fragColor;
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy); vec4 best = vec4(0.0); float bd2 = 1e18;
  for (int oy = -1; oy <= 1; oy++) for (int ox = -1; ox <= 1; ox++) {
    ivec2 q = px + ivec2(ox, oy) * uStep;
    if (q.x < 0 || q.y < 0 || q.x >= uGridSize.x || q.y >= uGridSize.y) continue;
    vec4 c = texelFetch(uPrevJfa, q, 0); if (c.a < 0.5) continue;
    vec2 d = vec2(px - unpackCoord(c)); float d2 = dot(d, d);
    if (d2 < bd2) { bd2 = d2; best = c; }
  }
  fragColor = best;
}`,
    cascadeLevel: `${GLSL_HEAD}
uniform sampler2D uScene, uJfaOccluder, uUpperCascade;
uniform ivec2 uGridSize;
uniform int uCascadeIndex, uNumCascades;
uniform float uBaseInterval, uRadianceScale;
out vec4 fragColor;

float occDist(vec2 p) {
  vec4 pk = texelFetch(uJfaOccluder, clamp(ivec2(p), ivec2(0), uGridSize - 1), 0);
  return pk.a < 0.5 ? 512.0 : length(p - (vec2(unpackCoord(pk)) + 0.5));
}

void main() {
  ivec2 frag = ivec2(gl_FragCoord.xy);
  int c = uCascadeIndex, dirSide = 1 << (c + 1), numDirs = dirSide * dirSide;
  int pW = uGridSize.x >> c, pH = uGridSize.y >> c;
  int tx = frag.x / pW, ty = frag.y / pH;
  int dirIdx = ty * dirSide + tx;
  float stride = float(1 << c);
  vec2 origin = (vec2(float(frag.x - tx * pW), float(frag.y - ty * pH)) + 0.5) * stride;
  float ang = (float(dirIdx) + 0.5) * (6.28318530718 / float(numDirs));
  vec2 dir = vec2(cos(ang), sin(ang)), invG = 1.0 / vec2(uGridSize);

  float tStart = (c == 0) ? 0.0 : uBaseInterval * float((1 << (2 * c)) - 1) / 3.0;
  float tEnd = uBaseInterval * float((1 << (2 * (c + 1))) - 1) / 3.0;
  float maxStep = max(1.0, (tEnd - tStart) / 14.0);
  vec3 rad = vec3(0.0);
  float trans = 1.0, t = tStart;

  for (int i = 0; i < 20; i++) {
    if (t >= tEnd) break;
    vec2 p = origin + dir * t;
    if (p.x < 0.0 || p.y < 0.0 || p.x >= float(uGridSize.x) || p.y >= float(uGridSize.y)) break;
    vec4 sc = texture(uScene, p * invG);
    if (sc.a > 0.75) { trans = 0.0; break; }
    float dt = min(tEnd - t, max(0.85, min(maxStep, occDist(p) * 0.72)));
    vec3 emit = sc.rgb * sc.rgb * 3.2;
    float lum = dot(emit, vec3(0.3333));
    float st = exp(-(0.0075 + lum * 0.045) * dt);
    rad += trans * emit * (1.0 - st) * 0.88;
    trans *= st;
    if (sc.a > 0.25 && sc.a < 0.75) {
      rad += trans * vec3(0.004, 0.009, 0.016) * dt * clamp(lum + length(rad), 0.0, 2.0);
      trans *= exp(-0.018 * dt);
    }
    t += dt;
  }

  if (trans > 0.002 && c < uNumCascades - 1) {
    int uSide = dirSide << 1, uW = pW >> 1, uH = pH >> 1;
    vec2 uC = clamp(origin / (stride * 2.0), vec2(0.5), vec2(float(uW) - 0.5, float(uH) - 0.5));
    vec2 invA = 1.0 / vec2(float(uGridSize.x * 2), float(uGridSize.y * 2));
    vec3 m = vec3(0.0);
    for (int k = 0; k < 4; k++) {
      int ud = (dirIdx << 2) + k, uy = ud / uSide, ux = ud - uy * uSide;
      m += texture(uUpperCascade, (vec2(float(ux * uW), float(uy * uH)) + uC) * invA).rgb / uRadianceScale;
    }
    rad += trans * m * 0.25;
  }
  fragColor = vec4(rad * uRadianceScale, trans);
}`,
    resolveComposite: `${GLSL_HEAD}
in vec2 vUv;
uniform sampler2D uCascade0, uCascadeProbeView, uScene, uJfaOccluder, uJfaPrism, uDiag;
uniform ivec2 uGridSize;
uniform float uRadianceScale, uTime;
uniform int uViewMode;
out vec4 fragColor;

float sdfTex(sampler2D t, vec2 uv) {
  vec2 p = uv * vec2(uGridSize);
  vec4 pk = texelFetch(t, clamp(ivec2(p), ivec2(0), uGridSize - 1), 0);
  return pk.a < 0.5 ? 512.0 : length(p - (vec2(unpackCoord(pk)) + 0.5));
}

vec3 sampleGI(vec2 uv) {
  vec2 c = clamp(uv, vec2(0.5) / vec2(uGridSize), 1.0 - vec2(0.5) / vec2(uGridSize)) * 0.5;
  return (texture(uCascade0, c).rgb + texture(uCascade0, c + vec2(0.5, 0.0)).rgb +
          texture(uCascade0, c + vec2(0.0, 0.5)).rgb + texture(uCascade0, c + vec2(0.5, 0.5)).rgb) * 0.25 / uRadianceScale;
}

vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }

void main() {
  vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
  vec4 sc = texture(uScene, uv);

  if (uViewMode == 1) {
    vec3 col = aces(texture(uCascadeProbeView, uv).rgb / uRadianceScale * 1.25 + sampleGI(uv) * 0.25);
    col += vec3(0.18, 0.58, 0.92) * smoothstep(0.14, 0.05, length(abs(fract(uv * vec2(uGridSize) / 8.0) - 0.5))) * 0.65;
    col = mix(col, vec3(0.35, 0.78, 1.0), step(0.985, max(fract(uv.x * 8.0), fract(uv.y * 8.0))) * 0.45);
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
    return;
  }
  if (uViewMode == 2) {
    float dO = sdfTex(uJfaOccluder, uv), dP = sdfTex(uJfaPrism, uv), d = min(dO, dP);
    vec3 base = dP < dO ? mix(vec3(0.03, 0.09, 0.16), vec3(0.35, 0.82, 0.98), exp(-d * 0.04))
                        : mix(vec3(0.03, 0.07, 0.12), vec3(0.95, 0.68, 0.32), exp(-d * 0.035));
    vec3 col = sc.a > 0.75 ? vec3(0.06, 0.07, 0.09) : base + smoothstep(0.92, 0.995, 0.5 + 0.5 * cos(d * 0.95 - uTime * 2.2)) * vec3(0.42, 0.78, 0.96) * 0.55;
    fragColor = vec4(col, 1.0);
    return;
  }
  if (uViewMode == 3) {
    vec4 dg = texture(uDiag, uv);
    float om = (dg.b - 0.5) * 2.0;
    vec3 col = sc.a > 0.75 ? vec3(0.08, 0.09, 0.12)
      : vec3(0.02, 0.025, 0.035) + vec3(0.96, 0.56, 0.20) * max(0.0, om) * 2.8 + vec3(0.24, 0.72, 0.98) * max(0.0, -om) * 2.8 + vec3(0.85, 0.92, 1.0) * pow(dg.a, 1.6) * 0.45;
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    return;
  }

  vec3 gi = sampleGI(uv), direct = sc.rgb * sc.rgb * 3.6;
  vec3 hdr = gi * 1.35 + direct * 1.25;
  // 5-tap tent filter on material field eliminates low-res texel staircase on optical rims
  vec2 e = 0.85 / vec2(uGridSize);
  float aL = texture(uScene, uv - vec2(e.x, 0.0)).a, aR = texture(uScene, uv + vec2(e.x, 0.0)).a;
  float aB = texture(uScene, uv - vec2(0.0, e.y)).a, aT = texture(uScene, uv + vec2(0.0, e.y)).a;
  float aSmooth = (sc.a * 2.0 + aL + aR + aB + aT) / 6.0;
  vec2 grad = vec2(aR - aL, aT - aB);
  float edge = clamp(length(grad) * 2.4, 0.0, 1.0);

  float prismMask = smoothstep(0.24, 0.36, aSmooth) * (1.0 - smoothstep(0.64, 0.76, aSmooth));
  if (prismMask > 0.005) {
    vec2 n = length(grad) > 1e-3 ? normalize(grad) : vec2(0.0, 1.0);
    vec3 ref = vec3(sampleGI(uv - n * 0.016).r, sampleGI(uv - n * 0.026).g, sampleGI(uv - n * 0.038).b);
    hdr = mix(hdr, ref * 1.85 + direct * 0.75 + vec3(0.32, 0.74, 1.0) * edge * (0.2 + 0.85 * length(ref)) + vec3(0.012, 0.026, 0.048), prismMask);
  }
  float occMask = smoothstep(0.70, 0.84, aSmooth);
  if (occMask > 0.005) {
    vec3 rim = (sampleGI(uv + vec2(e.x * 2.5, 0.0)) + sampleGI(uv - vec2(e.x * 2.5, 0.0)) + sampleGI(uv + vec2(0.0, e.y * 2.5)) + sampleGI(uv - vec2(0.0, e.y * 2.5))) * 0.25;
    hdr = mix(hdr, vec3(0.010, 0.012, 0.017) + rim * edge * 0.9, occMask);
  }
  vec2 c = vUv - 0.5;
  fragColor = vec4(pow(aces(hdr * (1.0 - dot(c, c) * 0.22) * 0.92), vec3(1.0 / 2.2)), 1.0);
}`,
};
function buildProg(gl, vsSrc, fsSrc) {
    const compile = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
            throw new Error(`GLSL error: ${gl.getShaderInfoLog(s)}`);
        return s;
    };
    const vs = compile(gl.VERTEX_SHADER, vsSrc), fs = compile(gl.FRAGMENT_SHADER, fsSrc), p = gl.createProgram();
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS))
        throw new Error(`GLSL link: ${gl.getProgramInfoLog(p)}`);
    return p;
}
export class RadianceCascadesGPU {
    gl;
    gridW;
    gridH;
    numCascades = 5;
    radianceScale;
    vao;
    progSeed;
    progJfa;
    progCascade;
    progResolve;
    sceneTex;
    diagTex;
    jfaOcc;
    jfaPrism;
    cascades;
    probeView;
    constructor(gl, gridW, gridH) {
        this.gl = gl;
        this.gridW = gridW;
        this.gridH = gridH;
        const flt = !!gl.getExtension('EXT_color_buffer_float');
        gl.getExtension('OES_texture_float_linear');
        this.radianceScale = flt ? 1.0 : 0.25;
        this.vao = gl.createVertexArray();
        this.progSeed = buildProg(gl, RADIANCE_SHADERS.vertex, RADIANCE_SHADERS.jfaSeed);
        this.progJfa = buildProg(gl, RADIANCE_SHADERS.vertex, RADIANCE_SHADERS.jfaStep);
        this.progCascade = buildProg(gl, RADIANCE_SHADERS.vertex, RADIANCE_SHADERS.cascadeLevel);
        this.progResolve = buildProg(gl, RADIANCE_SHADERS.vertex, RADIANCE_SHADERS.resolveComposite);
        this.sceneTex = this.tex(gridW, gridH, gl.RGBA8, gl.UNSIGNED_BYTE, gl.LINEAR);
        this.diagTex = this.tex(gridW, gridH, gl.RGBA8, gl.UNSIGNED_BYTE, gl.LINEAR);
        this.jfaOcc = [this.target(gridW, gridH, gl.RGBA8, gl.UNSIGNED_BYTE, gl.NEAREST), this.target(gridW, gridH, gl.RGBA8, gl.UNSIGNED_BYTE, gl.NEAREST)];
        this.jfaPrism = [this.target(gridW, gridH, gl.RGBA8, gl.UNSIGNED_BYTE, gl.NEAREST), this.target(gridW, gridH, gl.RGBA8, gl.UNSIGNED_BYTE, gl.NEAREST)];
        const ci = flt ? gl.RGBA16F : gl.RGBA8, ct = flt ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
        this.cascades = [this.target(gridW * 2, gridH * 2, ci, ct, gl.LINEAR), this.target(gridW * 2, gridH * 2, ci, ct, gl.LINEAR)];
        this.probeView = this.target(gridW * 2, gridH * 2, ci, ct, gl.LINEAR);
    }
    tex(w, h, internal, type, filter) {
        const { gl } = this, t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, gl.RGBA, type, null);
        for (const [p, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
            gl.texParameteri(gl.TEXTURE_2D, p, v);
        return t;
    }
    target(w, h, internal, type, filter) {
        const { gl } = this, tex = this.tex(w, h, internal, type, filter), fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        return { tex, fbo };
    }
    bindTextures(list) {
        list.forEach((t, i) => { this.gl.activeTexture(this.gl.TEXTURE0 + i); this.gl.bindTexture(this.gl.TEXTURE_2D, t); });
    }
    runJfa(pair, aMin, aMax) {
        const { gl } = this;
        gl.viewport(0, 0, this.gridW, this.gridH);
        gl.useProgram(this.progSeed);
        gl.bindFramebuffer(gl.FRAMEBUFFER, pair[0].fbo);
        this.bindTextures([this.sceneTex]);
        gl.uniform1i(gl.getUniformLocation(this.progSeed, 'uScene'), 0);
        gl.uniform1f(gl.getUniformLocation(this.progSeed, 'uTargetAlphaMin'), aMin);
        gl.uniform1f(gl.getUniformLocation(this.progSeed, 'uTargetAlphaMax'), aMax);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.useProgram(this.progJfa);
        gl.uniform1i(gl.getUniformLocation(this.progJfa, 'uPrevJfa'), 0);
        gl.uniform2i(gl.getUniformLocation(this.progJfa, 'uGridSize'), this.gridW, this.gridH);
        const stepLoc = gl.getUniformLocation(this.progJfa, 'uStep');
        let step = 1, src = 0;
        while (step * 2 < Math.max(this.gridW, this.gridH))
            step <<= 1;
        const schedule = [1];
        for (let s = step; s >= 1; s >>= 1)
            schedule.push(s);
        schedule.push(2, 1);
        for (const s of schedule) {
            const dst = 1 - src;
            gl.bindFramebuffer(gl.FRAMEBUFFER, pair[dst].fbo);
            this.bindTextures([pair[src].tex]);
            gl.uniform1i(stepLoc, s);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            src = dst;
        }
        return pair[src].tex;
    }
    render(rgbaEmit, rgbaDiag, viewMode, timeSec) {
        const { gl } = this;
        gl.bindVertexArray(this.vao);
        gl.disable(gl.BLEND);
        gl.disable(gl.DEPTH_TEST);
        this.bindTextures([this.sceneTex]);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.gridW, this.gridH, gl.RGBA, gl.UNSIGNED_BYTE, rgbaEmit);
        if (viewMode === 3) {
            this.bindTextures([this.diagTex]);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.gridW, this.gridH, gl.RGBA, gl.UNSIGNED_BYTE, rgbaDiag);
        }
        const occTex = this.runJfa(this.jfaOcc, 0.75, 1.0), priTex = viewMode === 2 ? this.runJfa(this.jfaPrism, 0.25, 0.74) : occTex;
        gl.viewport(0, 0, this.gridW * 2, this.gridH * 2);
        gl.useProgram(this.progCascade);
        ['uScene', 'uJfaOccluder', 'uUpperCascade'].forEach((n, i) => gl.uniform1i(gl.getUniformLocation(this.progCascade, n), i));
        gl.uniform2i(gl.getUniformLocation(this.progCascade, 'uGridSize'), this.gridW, this.gridH);
        gl.uniform1i(gl.getUniformLocation(this.progCascade, 'uNumCascades'), this.numCascades);
        gl.uniform1f(gl.getUniformLocation(this.progCascade, 'uBaseInterval'), 2.1);
        gl.uniform1f(gl.getUniformLocation(this.progCascade, 'uRadianceScale'), this.radianceScale);
        const cLoc = gl.getUniformLocation(this.progCascade, 'uCascadeIndex');
        let upper = this.cascades[1].tex, idx = 0;
        for (let c = this.numCascades - 1; c >= 0; c--) {
            const snap = c === 2 && viewMode === 1, dst = snap ? this.probeView : this.cascades[idx];
            gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
            this.bindTextures([this.sceneTex, occTex, upper]);
            gl.uniform1i(cLoc, c);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            upper = dst.tex;
            if (!snap)
                idx = 1 - idx;
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.useProgram(this.progResolve);
        this.bindTextures([upper, viewMode === 1 ? this.probeView.tex : upper, this.sceneTex, occTex, priTex, this.diagTex]);
        ['uCascade0', 'uCascadeProbeView', 'uScene', 'uJfaOccluder', 'uJfaPrism', 'uDiag'].forEach((n, i) => gl.uniform1i(gl.getUniformLocation(this.progResolve, n), i));
        gl.uniform2i(gl.getUniformLocation(this.progResolve, 'uGridSize'), this.gridW, this.gridH);
        gl.uniform1f(gl.getUniformLocation(this.progResolve, 'uRadianceScale'), this.radianceScale);
        gl.uniform1i(gl.getUniformLocation(this.progResolve, 'uViewMode'), viewMode);
        gl.uniform1f(gl.getUniformLocation(this.progResolve, 'uTime'), timeSec);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
}
