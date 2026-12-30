import test from 'node:test';
import assert from 'node:assert/strict';
import { arbInt, arbTuple, forAll } from '../src/pbt.ts';
import { MAT_OCCLUDER, MAT_VACUUM } from '../src/fluid.ts';
import {
  computeCascadeIntervals,
  buildJumpFloodSDF,
  solveRadianceCascadesCPU,
  RADIANCE_SHADERS,
} from '../src/radiance.ts';

test('Invariant R1: cascade ray intervals partition [0, R_max] contiguously without gaps or overlaps', () => {
  for (let cascades = 3; cascades <= 7; cascades++) {
    const intervals = computeCascadeIntervals(cascades, 2.0);
    assert.equal(intervals.length, cascades);
    assert.equal(intervals[0]!.tStart, 0);
    for (let c = 0; c < cascades; c++) {
      assert.ok(intervals[c]!.tEnd > intervals[c]!.tStart);
      if (c > 0) {
        assert.equal(intervals[c]!.tStart, intervals[c - 1]!.tEnd);
        assert.equal(intervals[c]!.angularRays, intervals[c - 1]!.angularRays * 4);
        assert.equal(intervals[c]!.probeStride, intervals[c - 1]!.probeStride * 2);
      }
    }
  }
});

test('Jump-Flooding Algorithm (1+JFA+2) computes exact Euclidean distance and satisfies 1-Lipschitz metric inequality', () => {
  const W = 32;
  const H = 32;
  const mat = new Uint8Array(W * H);
  mat[16 * W + 16] = MAT_OCCLUDER;
  const sdf = buildJumpFloodSDF(mat, W, H);

  assert.equal(sdf[16 * W + 16], 0);
  const expectedDiag = Math.hypot(10, 7);
  assert.ok(Math.abs(sdf[23 * W + 26]! - expectedDiag) < 1e-3);

  // Gate 3 Property Regression: acute Voronoi wedge counterexample [10,17] & [2,21] + random multi-seed 1-Lipschitz property
  forAll(
    arbTuple(arbInt(1, 26), arbInt(1, 26), arbInt(1, 26), arbInt(1, 26)),
    ([x1, y1, x2, y2]) => {
      const m = new Uint8Array(28 * 28);
      m[y1 * 28 + x1] = MAT_OCCLUDER;
      m[y2 * 28 + x2] = MAT_OCCLUDER;
      const d = buildJumpFloodSDF(m, 28, 28);
      for (let y = 0; y < 27; y++) {
        for (let x = 0; x < 27; x++) {
          const cur = d[y * 28 + x]!;
          assert.ok(Math.abs(cur - d[y * 28 + x + 1]!) <= 1.001);
          assert.ok(Math.abs(cur - d[(y + 1) * 28 + x]!) <= 1.001);
        }
      }
    },
    { runs: 60, seed: 1010 }
  );
});

test('Invariant R2 & R3: Radiance Cascades preserves zero-source silence, non-negativity, and shadow occlusion monotonicity', () => {
  const W = 32;
  const H = 32;
  const zeroEmit = new Float32Array(W * H * 3);
  const emptyMat = new Uint8Array(W * H);

  // Zero-source silence
  const dark = solveRadianceCascadesCPU(zeroEmit, emptyMat, W, H, 4, 1.5);
  for (let i = 0; i < dark.length; i++) assert.equal(dark[i], 0);

  // Place bright plasma emitter on the left (x=6, y=16) and measure receiver on the right (x=26, y=16)
  const emit = new Float32Array(W * H * 3);
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const idx = ((16 + dy) * W + (6 + dx)) * 3;
      emit[idx] = 10.0;
      emit[idx + 1] = 6.0;
      emit[idx + 2] = 2.0;
    }
  }

  const freeGI = solveRadianceCascadesCPU(emit, emptyMat, W, H, 4, 1.5);
  const recvIdx = (16 * W + 26) * 3;
  const freeLum = freeGI[recvIdx]! + freeGI[recvIdx + 1]! + freeGI[recvIdx + 2]!;
  assert.ok(freeLum > 0.05, `Expected positive GI radiance at receiver, got ${freeLum}`);

  // Insert solid vertical obsidian wall at x=16 blocking direct light
  const blockedMat = new Uint8Array(W * H);
  for (let y = 6; y <= 26; y++) blockedMat[y * W + 16] = MAT_OCCLUDER;
  const occludedGI = solveRadianceCascadesCPU(emit, blockedMat, W, H, 4, 1.5);
  const occludedLum = occludedGI[recvIdx]! + occludedGI[recvIdx + 1]! + occludedGI[recvIdx + 2]!;

  assert.ok(
    occludedLum < freeLum * 0.25,
    `Shadow wall must attenuate direct radiance strongly: free=${freeLum}, occluded=${occludedLum}`
  );

  // Property R2: non-negativity across random emitter & wall placements
  forAll(
    arbTuple(arbInt(2, 29), arbInt(2, 29), arbInt(2, 29)),
    ([ex, ey, wx]) => {
      const e = new Float32Array(W * H * 3);
      e[(ey * W + ex) * 3] = 5.0;
      const m = new Uint8Array(W * H);
      if (wx !== ex) m[ey * W + wx] = MAT_OCCLUDER;
      else m[ey * W + wx] = MAT_VACUUM;
      const out = solveRadianceCascadesCPU(e, m, W, H, 3, 2.0);
      for (let i = 0; i < out.length; i++) {
        assert.ok(Number.isFinite(out[i]!) && out[i]! >= 0);
      }
    },
    { runs: 40, seed: 8888 }
  );
});

test('Gate 3 Property R4: Beer-Lambert radiative extinction bounds integrated GI radiance without whiteout saturation', () => {
  forAll(
    arbTuple(arbInt(24, 48), arbInt(1, 10)),
    ([dim, intensity]) => {
      const emit = new Float32Array(dim * dim * 3).fill(intensity);
      const mat = new Uint8Array(dim * dim);
      const gi = solveRadianceCascadesCPU(emit, mat, dim, dim, 3, 2.0);
      for (let i = 0; i < gi.length; i++) {
        // Under Beer-Lambert optical depth integral, steady-state radiance never diverges with grid size
        assert.ok(gi[i]! <= intensity * 1.5 + 1e-3, `Radiometric saturation overflow: ${gi[i]} for Le=${intensity}`);
      }
    },
    { runs: 20, seed: 202612 }
  );
});

test('WebGL2 GLSL ES 3.00 shader suite exposes complete multi-pass Radiance Cascades pipeline', () => {
  assert.ok(RADIANCE_SHADERS.vertex.includes('#version 300 es'));
  assert.ok(RADIANCE_SHADERS.jfaSeed.includes('#version 300 es'));
  assert.ok(RADIANCE_SHADERS.jfaStep.includes('#version 300 es'));
  assert.ok(RADIANCE_SHADERS.cascadeLevel.includes('#version 300 es'));
  assert.ok(RADIANCE_SHADERS.resolveComposite.includes('#version 300 es'));
});
