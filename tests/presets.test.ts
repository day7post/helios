import test from 'node:test';
import assert from 'node:assert/strict';
import { FluidGrid } from '../src/fluid.ts';
import { compileExprWasm } from '../src/wasm-jit.ts';
import { OPTICAL_PRESETS, applyPreset } from '../src/presets.ts';

test('all 4 curated optical presets compile valid WASM SIMD fields and seed active luminescent scenes', () => {
  assert.equal(OPTICAL_PRESETS.length, 4);
  for (const preset of OPTICAL_PRESETS) {
    const grid = new FluidGrid(64, 36);
    const compiled = compileExprWasm(preset.formula);
    assert.equal(WebAssembly.validate(compiled.bytes), true);

    applyPreset(grid, preset);
    preset.emitContinuous(grid, 0.5);
    grid.applyWasmField(compiled, 0.5, preset.fieldStrength, 1 / 60);
    const metrics = grid.step(1 / 60);

    assert.ok(metrics.radiantFlux > 1.0, `Preset ${preset.id} produced dark scene`);
    assert.ok(Number.isFinite(metrics.kineticEnergy) && metrics.kineticEnergy > 0);
  }
});
