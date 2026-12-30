import test from 'node:test';
import assert from 'node:assert/strict';
import { arbFloat, arbTuple, forAll } from '../src/pbt.ts';
import { mapFluidToAcoustics } from '../src/audio.ts';

test('Property A1: modal acoustic synthesizer parameters stay strictly finite, bounded, and headroom-safe', () => {
  forAll(
    arbTuple(
      arbFloat(0, 1e6),
      arbFloat(0, 1e6),
      arbFloat(0, 1e6),
      arbFloat(-5, 5),
      arbFloat(-5, 5)
    ),
    ([kineticEnergy, enstrophy, radiantFlux, centroidX, centroidY]) => {
      const frame = mapFluidToAcoustics({
        kineticEnergy,
        enstrophy,
        radiantFlux,
        centroidX,
        centroidY,
      });
      assert.equal(frame.frequencies.length, 8);
      assert.equal(frame.gains.length, 8);

      let gainSum = 0;
      for (let i = 0; i < 8; i++) {
        const f = frame.frequencies[i]!;
        const g = frame.gains[i]!;
        assert.ok(Number.isFinite(f) && f >= 80 && f <= 2400, `Out-of-bounds frequency: ${f}`);
        assert.ok(Number.isFinite(g) && g >= 0 && g <= 0.25, `Out-of-bounds modal gain: ${g}`);
        gainSum += g;
      }
      assert.ok(gainSum <= 0.7, `Total modal gain exceeds clipping headroom: ${gainSum}`);
      assert.ok(frame.breathCutoff >= 150 && frame.breathCutoff <= 4000);
      assert.ok(frame.breathGain >= 0 && frame.breathGain <= 0.2);
      assert.ok(frame.pan >= -0.9 && frame.pan <= 0.9);
    },
    { runs: 250, seed: 777 }
  );
});
