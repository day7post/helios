import test from 'node:test';
import assert from 'node:assert/strict';
import { arbFloat, arbTuple, forAll } from '../src/pbt.ts';
import {
  parseExpr,
  optimizeExpr,
  formatExpr,
  evalExprJS,
  compileExprWasm,
  arbExprAST,
  CompileError,
} from '../src/wasm-jit.ts';

test('compiles raw WebAssembly SIMD binary with valid magic header and f32x4 opcodes', () => {
  const compiled = compileExprWasm('sin(x * pi + t) * cos(y * pi - t * 0.5)');
  assert.deepEqual(Array.from(compiled.bytes.slice(0, 4)), [0x00, 0x61, 0x73, 0x6d]);
  assert.equal(WebAssembly.validate(compiled.bytes), true);
  assert.equal(compiled.stackInfo.valid, true);
  assert.equal(compiled.stackInfo.finalDepth, 1);
  // Must emit real 0xFD WASM SIMD v128 instructions in disassembly
  assert.ok(compiled.disassembly.some((line) => line.includes('f32x4.')));
});

test('algebraic optimizer folds constant subtrees and neutral identities', () => {
  const ast = optimizeExpr(parseExpr('(x + 0) * 1 + (2 * 3 + 4) + y * 0'));
  assert.equal(formatExpr(ast), '(x + 10)');
});

test('reports precise CompileError on malformed expressions or unknown functions', () => {
  assert.throws(() => parseExpr('sin(x + )'), CompileError);
  assert.throws(() => parseExpr('unknownFn(x)'), CompileError);
  assert.throws(() => parseExpr('min(x)'), CompileError);
});

test('Property W1-W3: 200 random ASTs compile to valid WASM SIMD and match JS reference within 2.5e-3', () => {
  forAll(
    arbTuple(arbExprAST(4), arbFloat(-1.5, 1.5), arbFloat(-1.5, 1.5), arbFloat(0, 10)),
    ([ast, x, y, t]) => {
      const src = formatExpr(ast);
      const compiled = compileExprWasm(src);
      assert.equal(WebAssembly.validate(compiled.bytes), true);
      assert.equal(compiled.stackInfo.valid, true);

      const expected = evalExprJS(ast, x, y, t);
      const scalarActual = compiled.evalPoint(x, y, t);
      assert.ok(Number.isFinite(expected), `JS produced non-finite for ${src}`);
      assert.ok(Number.isFinite(scalarActual), `WASM scalar produced non-finite for ${src}`);

      const tol = Math.max(2.5e-3, Math.abs(expected) * 2.5e-3);
      assert.ok(
        Math.abs(scalarActual - expected) <= tol,
        `Mismatch for ${src} at (${x},${y},${t}): wasm=${scalarActual} vs js=${expected}`
      );
    },
    { runs: 200, seed: 4242 }
  );
});

test('Property W4: 4-wide WASM SIMD grid kernel matches JS reference and never emits NaN/Inf on adversarial division-by-zero & negative sqrt', () => {
  const adversarial = [
    '1 / (x - x) + sqrt(-abs(y) - 1)',
    'sin(x * tau + t) / (y * y - y * y) + hypot(x, y)',
    'tanh(x * 50) * max(min(x / y, 10), -10)',
  ];
  const W = 16;
  const H = 12;
  const out = new Float32Array(W * H);

  for (const formula of adversarial) {
    const compiled = compileExprWasm(formula);
    compiled.evalGridSIMD(out, W, H, 1.25);

    for (let j = 0; j < H; j++) {
      const y = (j + 0.5) / H * 2 - 1;
      for (let i = 0; i < W; i++) {
        const x = (i + 0.5) / W * 2 - 1;
        const simdVal = out[j * W + i]!;
        const refVal = evalExprJS(compiled.ast, x, y, 1.25);
        assert.ok(Number.isFinite(simdVal), `Non-finite SIMD output at (${i},${j}) for ${formula}`);
        const tol = Math.max(3e-3, Math.abs(refVal) * 3e-3);
        assert.ok(
          Math.abs(simdVal - refVal) <= tol,
          `SIMD grid mismatch for ${formula} at (${i},${j}): simd=${simdVal} vs ref=${refVal}`
        );
      }
    }
  }
});

test('Gate 3 Property Regression: Cody-Waite f32x4 range reduction preserves trig accuracy under near-singular division', () => {
  const sinMod = compileExprWasm('sin(x / 1e-5)');
  const cosMod = compileExprWasm('cos(x / 0)');
  forAll(
    arbFloat(-2, 2),
    (x) => {
      const sExpected = evalExprJS(sinMod.ast, x, 0, 0);
      const sActual = sinMod.evalPoint(x, 0, 0);
      const cExpected = evalExprJS(cosMod.ast, x, 0, 0);
      const cActual = cosMod.evalPoint(x, 0, 0);
      assert.ok(Math.abs(sActual - sExpected) < 5e-4, `sin high-freq drift at x=${x}: ${sActual} vs ${sExpected}`);
      assert.ok(Math.abs(cActual - cExpected) < 5e-4, `cos singular drift at x=${x}: ${cActual} vs ${cExpected}`);
    },
    { runs: 300, seed: 65 }
  );
});

