import test from 'node:test';
import assert from 'node:assert/strict';
import { arbFloat, arbInt, arbTuple, forAll } from '../src/pbt.ts';
import { compileExprWasm } from '../src/wasm-jit.ts';
import { FluidGrid, MAT_OCCLUDER, MAT_PRISM, MAT_VACUUM } from '../src/fluid.ts';

test('Invariant F3: pressure projection strictly reduces discrete velocity divergence L2 norm', () => {
  const grid = new FluidGrid(32, 32);
  grid.splatPlasma(0.5, 0.5, 18.0, -12.0, 0.14, [1.4, 0.7, 0.2]);
  // Inject artificial compressible radial divergence spike
  for (let y = 4; y < 28; y++) {
    for (let x = 4; x < 28; x++) {
      const idx = y * 32 + x;
      grid.vx[idx]! += (x - 16) * 0.45;
      grid.vy[idx]! += (y - 16) * 0.45;
    }
  }
  const divBefore = grid.computeDivergenceL2();
  assert.ok(divBefore > 1.0);
  grid.project(28);
  const divAfter = grid.computeDivergenceL2();
  assert.ok(divAfter < divBefore * 0.35, `Expected strong divergence drop, got ${divBefore} -> ${divAfter}`);

  // Gate 3 Property Test: Red-Black SOR projection strictly reduces L2 divergence across random compressible impulses
  forAll(
    arbTuple(arbFloat(0.25, 0.75), arbFloat(0.25, 0.75), arbFloat(3.0, 20.0)),
    ([cx, cy, amp]) => {
      const g = new FluidGrid(28, 28);
      const px = Math.round(cx * 27);
      const py = Math.round(cy * 27);
      for (let y = 3; y < 25; y++) {
        for (let x = 3; x < 25; x++) {
          const dx = x - px;
          const dy = y - py;
          const fall = Math.exp(-(dx * dx + dy * dy) / 18);
          g.vx[y * 28 + x] = dx * amp * fall;
          g.vy[y * 28 + x] = dy * amp * fall;
        }
      }
      const before = g.computeDivergenceL2();
      g.project(28);
      const after = g.computeDivergenceL2();
      assert.ok(after < before * 0.25, `SOR projection failed to attenuate smooth divergence: ${before} -> ${after}`);
    },
    { runs: 50, seed: 1729 }
  );
});

test('Invariant F2: solid obsidian occluders remain strictly impermeable with zero internal velocity', () => {
  const grid = new FluidGrid(32, 32);
  grid.paintMaterial(0.5, 0.5, 0.18, MAT_OCCLUDER);
  grid.splatPlasma(0.3, 0.5, 30, 0, 0.15, [2.0, 1.0, 0.4]);
  for (let s = 0; s < 8; s++) grid.step(1 / 60);

  let occluderCount = 0;
  for (let i = 0; i < grid.size; i++) {
    if (grid.material[i] === MAT_OCCLUDER) {
      occluderCount++;
      assert.equal(grid.vx[i], 0);
      assert.equal(grid.vy[i], 0);
    }
  }
  assert.ok(occluderCount > 10);
});

test('Invariant F4: passive radiant flux decays monotonically without external energy injection', () => {
  const grid = new FluidGrid(24, 24);
  grid.splatPlasma(0.5, 0.5, 4, -3, 0.2, [1.8, 0.9, 0.5]);
  let prevFlux = Infinity;
  for (let step = 0; step < 12; step++) {
    const metrics = grid.step(1 / 60, { dyeDissipation: 0.97, velocityDissipation: 0.98 });
    assert.ok(metrics.radiantFlux <= prevFlux + 1e-4, `Flux increased passively: ${prevFlux} -> ${metrics.radiantFlux}`);
    assert.ok(metrics.radiantFlux >= 0);
    prevFlux = metrics.radiantFlux;
  }
});

test('Property F1: random adversarial splats, prisms, vortices, and live WASM SIMD fields never produce NaN/Inf or negative radiance', () => {
  const jit = compileExprWasm('sin(x * tau + t) * cos(y * tau) / (x - x)');
  forAll(
    arbTuple(
      arbFloat(0, 1),
      arbFloat(0, 1),
      arbFloat(-500, 500),
      arbFloat(-500, 500),
      arbInt(0, 2)
    ),
    ([nx, ny, dx, dy, matCode]) => {
      const grid = new FluidGrid(20, 20);
      const mat = matCode === 1 ? MAT_OCCLUDER : matCode === 2 ? MAT_PRISM : MAT_VACUUM;
      if (mat !== MAT_VACUUM) grid.paintMaterial(0.5, 0.5, 0.15, mat);
      grid.vortices = [{ x: 0.4, y: 0.6, swirl: 12, pull: 4 }];
      grid.splatPlasma(nx, ny, dx, dy, 0.12, [3.0, 1.5, 0.5]);
      grid.applyWasmField(jit, 0.75, 8.0, 1 / 60);
      const m = grid.step(1 / 60);

      assert.ok(Number.isFinite(m.kineticEnergy) && m.kineticEnergy >= 0);
      assert.ok(Number.isFinite(m.enstrophy) && m.enstrophy >= 0);
      assert.ok(Number.isFinite(m.radiantFlux) && m.radiantFlux >= 0);

      for (let i = 0; i < grid.size; i++) {
        assert.ok(Number.isFinite(grid.vx[i]!) && Number.isFinite(grid.vy[i]!));
        assert.ok(Number.isFinite(grid.r[i]!) && grid.r[i]! >= 0);
        assert.ok(Number.isFinite(grid.g[i]!) && grid.g[i]! >= 0);
        assert.ok(Number.isFinite(grid.b[i]!) && grid.b[i]! >= 0);
      }
    },
    { runs: 60, seed: 31415 }
  );
});
