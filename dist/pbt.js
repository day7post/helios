/**
 * Zero-dependency deterministic Property-Based Testing (PBT) engine with counterexample shrinking.
 */
export class PropertyFailureError extends Error {
    original;
    counterexample;
    shrinkSteps;
    seed;
    runIndex;
    constructor(o) {
        super(`Property failed on run #${o.runIndex} (seed=${o.seed}) after ${o.shrinkSteps} shrinks.\nMinimal counterexample: ${JSON.stringify(o.counterexample)}\nCause: ${o.causeMessage}`);
        this.name = 'PropertyFailureError';
        this.original = o.original;
        this.counterexample = o.counterexample;
        this.shrinkSteps = o.shrinkSteps;
        this.seed = o.seed;
        this.runIndex = o.runIndex;
    }
}
export function createRng(seed) {
    let s = seed | 0;
    return () => {
        s = (s + 0x9e3779b9) | 0;
        const z = Math.imul(Math.imul(s ^ (s >>> 16), 0x85ebca6b) ^ (Math.imul(s ^ (s >>> 16), 0x85ebca6b) >>> 13), 0xc2b2ae35);
        return ((z ^ (z >>> 16)) >>> 0) / 4294967296;
    };
}
export function arbInt(min, max) {
    const t = min <= 0 && max >= 0 ? 0 : min > 0 ? min : max;
    return {
        generate: (rng) => min + Math.floor(rng() * (max - min + 1)),
        *shrink(v) { for (let d = v - t; d !== 0; d = (d / 2) | 0) {
            const c = v - d;
            if (c >= min && c <= max && c !== v)
                yield c;
        } },
    };
}
export function arbFloat(min, max) {
    const t = min <= 0 && max >= 0 ? 0 : min > 0 ? min : max;
    return {
        generate(rng) { const r = rng(); return r < 0.04 ? t : r < 0.06 ? min : r < 0.08 ? max : min + rng() * (max - min); },
        *shrink(v) {
            if (!Number.isFinite(v) || Math.abs(v - t) < 1e-9)
                return;
            yield t;
            const tr = Math.trunc(v);
            if (tr >= min && tr <= max && tr !== v && Math.abs(tr - t) < Math.abs(v - t))
                yield tr;
            for (let i = 0, s = (v - t) * 0.5; i < 12 && Math.abs(s) > 1e-6; i++, s *= 0.5) {
                const c = t + s;
                if (c >= min && c <= max)
                    yield Number(c.toFixed(6));
            }
        },
    };
}
export function arbOneOf(items) {
    return { generate: (rng) => items[Math.floor(rng() * items.length)], *shrink(v) { for (let i = 0, n = items.indexOf(v); i < n; i++)
            yield items[i]; } };
}
export function arbArray(item, minLen, maxLen) {
    return {
        generate(rng, sz) {
            const cap = Math.min(maxLen, Math.max(minLen, minLen + sz));
            return Array.from({ length: minLen + Math.floor(rng() * (cap - minLen + 1)) }, () => item.generate(rng, sz));
        },
        *shrink(arr) {
            if (arr.length > minLen) {
                for (let k = Math.max(1, arr.length >> 1); k >= 1; k >>= 1)
                    if (arr.length - k >= minLen) {
                        yield arr.slice(k);
                        yield arr.slice(0, arr.length - k);
                    }
                for (let i = 0; i < arr.length && arr.length - 1 >= minLen; i++)
                    yield [...arr.slice(0, i), ...arr.slice(i + 1)];
            }
            for (let i = 0; i < arr.length; i++)
                for (const s of item.shrink(arr[i])) {
                    const c = arr.slice();
                    c[i] = s;
                    yield c;
                }
        },
    };
}
export function arbTuple(...arbs) {
    return {
        generate: (rng, sz) => arbs.map((a) => a.generate(rng, sz)),
        *shrink(tup) { for (let i = 0; i < arbs.length; i++)
            for (const s of arbs[i].shrink(tup[i])) {
                const n = tup.slice();
                n[i] = s;
                yield n;
            } },
    };
}
export function forAll(arb, pred, opts = {}) {
    const runs = opts.runs ?? 100, seed = opts.seed ?? 0x20261229, maxS = opts.maxShrinks ?? 400, rng = createRng(seed);
    const check = (v) => { try {
        return pred(v) === false ? 'Predicate returned false' : null;
    }
    catch (e) {
        return e instanceof Error ? e.message : String(e);
    } };
    for (let i = 0; i < runs; i++) {
        const sample = arb.generate(rng, 1 + Math.floor((i / Math.max(1, runs - 1)) * 16));
        let msg = check(sample);
        if (msg !== null) {
            let cur = sample, steps = 0;
            outer: while (steps < maxS) {
                for (const cand of arb.shrink(cur)) {
                    const m = check(cand);
                    if (m !== null) {
                        cur = cand;
                        msg = m;
                        steps++;
                        continue outer;
                    }
                }
                break;
            }
            throw new PropertyFailureError({ original: sample, counterexample: cur, shrinkSteps: steps, seed, runIndex: i, causeMessage: msg });
        }
    }
    return { runs, seed };
}
