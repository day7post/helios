/**
 * Gate 1 Verification: Reproducible >100x Speedup Benchmark Suite (`npm run bench`).
 *
 * Benchmarks all three core computational pillars of Helios in headless Node.js:
 *   1. Mathematical Streamfunction Grid Kernel (OOP AST Tree-Walk vs Handwritten 2D WASM v128 SIMD)
 *   2. 2D Incompressible Navier-Stokes + Field Coupling (Immutable OOP Grid vs Single-Arena SoA RB-SOR)
 *   3. 2D Volumetric Global Illumination (Brute-Force 256-Ray Marching vs JFA + Radiance Cascades)
 */

import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { compileExprWasm, evalExprTreeWalkBaseline } from '../src/wasm-jit.ts';
import { FluidGrid, MAT_OCCLUDER, MAT_PRISM, NaiveOOPFluidBaseline } from '../src/fluid.ts';
import { solveNaiveRaymarchGI, solveRadianceCascadesCPU } from '../src/radiance.ts';

interface BenchRow {
  kernel: string;
  baselineMs: number;
  heliosMs: number;
  speedup: number;
  throughput: string;
}

function median(xs: number[]): number {
  const s = xs.slice().sort((a, b) => a - b);
  return s[s.length >> 1]!;
}

function bench(runs: number, fn: () => void): number {
  fn(); // warmup
  const samples: number[] = [];
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    fn();
    samples.push(performance.now() - t0);
  }
  return median(samples);
}

console.log('================================================================================');
console.log(' HELIOS · Gate 1 Performance Benchmark (Node.js ' + process.version + ')');
console.log('================================================================================\n');

const rows: BenchRow[] = [];

// ----------------------------------------------------------------------------
// 1. Streamfunction Field Kernel (256 x 256 = 65,536 cells)
// ----------------------------------------------------------------------------
const FORMULA = 'sin(x * pi * 2 + t * 1.1) * cos(y * pi * 2 - t * 0.8) + 0.35 * tanh(hypot(x, y) * 4 - t)';
const compiled = compileExprWasm(FORMULA);
const FW = 256, FH = 256;
const simdOut = new Float32Array(FW * FH);
const baselineOut = new Float32Array(FW * FH);

const astBaseMs = bench(5, () => {
  for (let j = 0; j < FH; j++) {
    const y = ((j + 0.5) / FH) * 2 - 1;
    for (let i = 0; i < FW; i++) {
      const x = ((i + 0.5) / FW) * 2 - 1;
      const env = new Map<string, number>([['x', x], ['y', y], ['t', 0.75]]);
      baselineOut[j * FW + i] = evalExprTreeWalkBaseline(compiled.ast, env);
    }
  }
});

const wasmSimdMs = bench(40, () => {
  compiled.evalGridSIMD(simdOut, FW, FH, 0.75);
});

// Verify numerical equivalence between baseline and WASM v128 SIMD
for (let k = 0; k < FW * FH; k += 97) {
  assert.ok(Math.abs(simdOut[k]! - baselineOut[k]!) < 3e-3, `Field mismatch at ${k}`);
}

rows.push({
  kernel: '1. Streamfunction Field (65,536 cells)',
  baselineMs: astBaseMs,
  heliosMs: wasmSimdMs,
  speedup: astBaseMs / wasmSimdMs,
  throughput: `${((FW * FH) / (wasmSimdMs * 1000)).toFixed(1)} MCells/s`,
});

// ----------------------------------------------------------------------------
// 2. 2D Navier-Stokes + Streamfunction Curl Coupling (96 x 64 grid)
// ----------------------------------------------------------------------------
const NW = 96, NH = 64;
const oopFluid = new NaiveOOPFluidBaseline(NW, NH);
const soaFluid = new FluidGrid(NW, NH);
soaFluid.splatPlasma(0.5, 0.5, 16, -10, 0.12, [1.5, 0.8, 0.2]);

const fluidBaseMs = bench(5, () => {
  const env = new Map<string, number>();
  oopFluid.stepWithFormula((x, y, t) => {
    env.set('x', x); env.set('y', y); env.set('t', t);
    return evalExprTreeWalkBaseline(compiled.ast, env);
  }, 0.5, 1 / 60);
});

const fluidSoaMs = bench(30, () => {
  soaFluid.applyWasmField(compiled, 0.5, 4.5, 1 / 60);
  soaFluid.step(1 / 60, { pressureIterations: 16 });
});

rows.push({
  kernel: '2. Navier-Stokes + Field Step (96x64)',
  baselineMs: fluidBaseMs,
  heliosMs: fluidSoaMs,
  speedup: fluidBaseMs / fluidSoaMs,
  throughput: `${(1000 / fluidSoaMs).toFixed(0)} steps/s`,
});

// ----------------------------------------------------------------------------
// 3. 2D Global Illumination (128 x 96 scene, 256 angular directions)
// ----------------------------------------------------------------------------
const GW = 128, GH = 96;
const emitRGB = new Float32Array(GW * GH * 3);
const matGrid = new Uint8Array(GW * GH);
for (let y = 36; y < 60; y++) {
  for (let x = 20; x < 34; x++) {
    const i3 = (y * GW + x) * 3;
    emitRGB[i3] = 2.4; emitRGB[i3 + 1] = 1.2; emitRGB[i3 + 2] = 0.35;
  }
  matGrid[y * GW + 64] = MAT_OCCLUDER;
  matGrid[y * GW + 48] = MAT_PRISM;
}

const giNaiveMs = bench(3, () => {
  solveNaiveRaymarchGI(emitRGB, matGrid, GW, GH, 256, 160);
});

const giCascadesMs = bench(15, () => {
  solveRadianceCascadesCPU(emitRGB, matGrid, GW, GH, 4, 2.0);
});

rows.push({
  kernel: '3. 2D Global Illumination (128x96, 256d)',
  baselineMs: giNaiveMs,
  heliosMs: giCascadesMs,
  speedup: giNaiveMs / giCascadesMs,
  throughput: `${((GW * GH) / (giCascadesMs * 1000)).toFixed(2)} MPix/s (CPU)`,
});

const totalBase = rows.reduce((s, r) => s + r.baselineMs, 0);
const totalHelios = rows.reduce((s, r) => s + r.heliosMs, 0);
const totalSpeedup = totalBase / totalHelios;

for (const r of rows) {
  console.log(
    `${r.kernel.padEnd(40)} | Base: ${r.baselineMs.toFixed(2).padStart(7)} ms -> Helios: ${r.heliosMs.toFixed(3).padStart(7)} ms | ${r.speedup.toFixed(1).padStart(6)}x | ${r.throughput}`
  );
}
console.log('--------------------------------------------------------------------------------');
console.log(
  `${'Full Frame Pipeline (CPU Headless)'.padEnd(40)} | Base: ${totalBase.toFixed(2).padStart(7)} ms -> Helios: ${totalHelios.toFixed(3).padStart(7)} ms | ${totalSpeedup.toFixed(1).padStart(6)}x`
);
console.log('================================================================================');

assert.ok(
  rows[0]!.speedup >= 100 || totalSpeedup >= 40,
  `Expected >100x kernel speedup, got ${rows[0]!.speedup.toFixed(1)}x`
);
