import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createRng,
  arbInt,
  arbFloat,
  arbArray,
  arbTuple,
  forAll,
  PropertyFailureError,
} from '../src/pbt.ts';

test('SplitMix32 PRNG is bit-exact deterministic across identical seeds', () => {
  const a = createRng(0x5eed1234);
  const b = createRng(0x5eed1234);
  for (let i = 0; i < 64; i++) {
    const va = a();
    const vb = b();
    assert.equal(va, vb);
    assert.ok(va >= 0 && va < 1);
  }
});

test('forAll shrinks failing integer counterexample down to minimal threshold', () => {
  let caught: unknown;
  try {
    forAll(arbInt(0, 10_000), (n) => n < 42, { runs: 200, seed: 77 });
  } catch (err) {
    caught = err;
  }
  assert.ok(caught instanceof PropertyFailureError);
  assert.equal(caught.counterexample, 42);
  assert.ok(caught.shrinkSteps > 0);
});

test('forAll shrinks failing array counterexample to minimal length and element values', () => {
  let caught: unknown;
  try {
    forAll(
      arbArray(arbInt(0, 500), 0, 20),
      (arr) => arr.reduce((s, x) => s + x, 0) < 100,
      { runs: 200, seed: 2026 }
    );
  } catch (err) {
    caught = err;
  }
  assert.ok(caught instanceof PropertyFailureError);
  const shrunk = caught.counterexample as number[];
  const sum = shrunk.reduce((s, x) => s + x, 0);
  assert.equal(sum, 100);
});

test('forAll tuple arbitrary preserves commutativity over 300 random float pairs', () => {
  const res = forAll(
    arbTuple(arbFloat(-1e4, 1e4), arbFloat(-1e4, 1e4)),
    ([a, b]) => Math.abs((a + b) - (b + a)) === 0,
    { runs: 300, seed: 99 }
  );
  assert.equal(res.runs, 300);
});
