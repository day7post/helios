# HELIOS Implementation Plan

> **For agentic workers:** Executed inline via TDD (`superpowers:test-driven-development` + `superpowers:executing-plans`) followed by Mandatory Four-Gate Product Engineering Audit.

**Goal:** Build, formally audit, benchmark (>100x speedup), visually verify in a live browser, and publish `day7post/helios` with live GitHub Pages deployment.

**Architecture:** Five zero-dependency TypeScript modules (`pbt`, `wasm-jit`, `fluid`, `radiance`, `audio`) + WebGL2 optical laboratory frontend (`app.ts`, `index.html`, `styles.css`), verified by Node 24 native test runner (`tests/*.test.ts`), invariant prover (`scripts/invariant-audit.ts`), and three-tier speedup benchmark (`scripts/bench.ts`).

**Tech Stack:** Pure TypeScript (ES2022), raw WebAssembly 1.0 + `v128` SIMD binary emission, WebGL2 GLSL ES 3.00 multi-pass ping-pong FBO pipeline, Web Audio API, Node.js 24 native test runner.

**Spec:** `docs/specs/2026-12-29-helios-design.md`

## Global Constraints
- Zero runtime npm dependencies (`dependencies` absent / empty in `package.json`).
- All arithmetic in WASM SIMD and fluid/radiance kernels must guarantee zero `NaN`/`Infinity` escape under arbitrary finite user expressions and extreme mouse inputs.
- Static assets (`index.html`, `styles.css`, compiled `dist/*.js`) must run directly from any static sub-path (`./` relative imports) so `https://day7post.github.io/helios/` works with zero build server required at runtime.

## Review Focus
1. Division by zero or negative `sqrt` in user-typed live JIT formulas (`1 / (x - x)`, `sqrt(-1)`) -> Protected branchless `div_safe` and `sqrt(max(0, v))` in both JS reference and WASM SIMD bytecode so the simulation never poisons textures with `NaN`.
2. Signed LEB128 encoding edge cases for negative integers and `0xFD` multi-byte SIMD opcodes >= 128 (e.g., `f32x4.add = 0xFD 0xE4 0x01`) -> Explicit multi-byte uLEB128 opcode tests + `WebAssembly.validate`.
3. Extreme mouse velocity / rapid resize spikes injecting huge impulses into fluid -> Velocity clamping (`MAX_VEL`) and aspect-aware coordinate normalization.
4. WebGL2 floating-point FBO availability across GPUs -> Probe `EXT_color_buffer_float` with automatic fallback to `RGBA16F` / normalized `RGBA8` encoding so every desktop and mobile WebGL2 device renders cleanly.
5. Audio autoplay policy in modern browsers -> Lazy `AudioContext` instantiation / `resume()` bound strictly to user pointer/button gesture with clean visual state sync.

---

### Task 1: Shrinking Property-Based Testing Engine (`src/pbt.ts`)
- **Files**: Create `src/pbt.ts`, Test `tests/pbt.test.ts`
- **Steps**: Write failing test for deterministic seeded `forAll` + minimal counterexample shrinking on numbers/arrays/trees -> verify RED -> implement compact `SplitMix32` + `Arbitrary<T>` shrinking engine -> verify GREEN.

### Task 2: Zero-Dependency AST → Raw WASM SIMD (`v128`) JIT Compiler (`src/wasm-jit.ts`)
- **Files**: Create `src/wasm-jit.ts`, Test `tests/wasm-jit.test.ts`
- **Steps**: Write failing tests + property tests (`WebAssembly.validate`, stack depth verifier, `evalPoint` & 4-wide `evalFieldSIMD` differential equivalence against JS across 300+ random ASTs including `sin`, `cos`, `sqrt`, `/`, `abs`, `min`, `max`, syntax error diagnostics, and hex disassembly) -> verify RED -> implement tokenizer, Pratt parser, constant folder, LEB128 & WASM SIMD binary emitter -> verify GREEN.

### Task 3: Zero-Allocation SoA Navier-Stokes + Vorticity Confinement Solver (`src/fluid.ts`)
- **Files**: Create `src/fluid.ts`, Test `tests/fluid.test.ts`
- **Steps**: Write failing tests + property tests (obstacle impermeability, divergence reduction after pressure projection, passive energy monotonicity, WASM-SIMD force field coupling, zero `NaN`/`Inf` under adversarial impulses, and equivalence/speedup baseline interface) -> verify RED -> implement contiguous SoA solver + OOP reference baseline -> verify GREEN.

### Task 4: Jump-Flood SDF & Hierarchical Radiance Cascades GI (`src/radiance.ts`)
- **Files**: Create `src/radiance.ts`, Test `tests/radiance.test.ts`
- **Steps**: Write failing tests + property tests (ray-interval partition completeness, Euclidean JFA SDF accuracy, radiometric non-negativity, shadow occlusion monotonicity, WebGL2 GLSL shader source integrity & pass specs) -> verify RED -> implement JFA + Radiance Cascades CPU kernel and WebGL2 multi-pass GPU renderer -> verify GREEN.

### Task 5: Physical Modal Acoustic Synthesizer & Optical Bench UI (`src/audio.ts`, `src/app.ts`, `index.html`, `styles.css`)
- **Files**: Create `src/audio.ts`, `src/app.ts`, `index.html`, `styles.css`, Test `tests/audio.test.ts`
- **Steps**: TDD pure modal frequency/gain mapping from fluid observables (`kineticEnergy`, `enstrophy`, `radiantFlux`, `centroidX`), build full-bleed WebGL2 optical laboratory UI with 4 curated presets, 4 physical brushes, X-Ray inspection modes, and live WASM SIMD JIT editor + live bytecode hex dump + in-browser benchmark trigger -> compile `npm run build` -> verify visually in live browser via `browser` subagent!

### Task 6: Four-Gate Product Engineering Audit, CI, Docs & GitHub Pages Launch
- **Files**: Create `scripts/bench.ts`, `scripts/invariant-audit.ts`, `.github/workflows/ci-pages.yml`, `README.md`
- **Steps**:
  1. Execute Gate 1 (`>100x` measured speedup benchmark across Fluid + Radiance Cascades + WASM SIMD JIT).
  2. Execute Gate 2 (`50%` codebase compression audit — eliminate verbose ceremony via data-driven opcode/shader/preset tables while preserving 100% test green).
  3. Execute Gate 3 (Every edge case & fixed bug codified as a shrinking `forAll` property test).
  4. Execute Gate 4 (Formal invariant proof & counterexample search script `npm run audit`).
  5. Create public GitHub repo `day7post/helios`, push clean commits, enable GitHub Pages, update/verify live URL `https://day7post.github.io/helios/` in browser!
