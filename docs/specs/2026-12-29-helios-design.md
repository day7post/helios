# HELIOS · 赫利俄斯 — Architectural & Visual Design Specification

## 1. Intent & Dual Mandate
Build a flagship zero-dependency interactive physics, graphics, and compiler showcase repository (`day7post/helios`) that simultaneously delivers:
1. **5-Second Sensory Impact (`https://day7post.github.io/helios/`)**: Zero-loading-screen, 60–120 FPS interactive **Radiance Cascades 2D Global Illumination + Navier-Stokes Luminescent Fluid + Dielectric Optical Prisms + Modal Acoustic Synthesis** directly in the browser.
2. **Systems Engineering Rigor (`git clone` + `npm run verify`)**: Zero runtime dependencies; handwritten **Expression DSL → Raw WebAssembly `v128` SIMD Binary JIT Compiler**, Jump-Flood Euclidean SDF + Hierarchical Radiance Cascades solver, cache-aligned SoA fluid kernel, shrinking Property-Based Testing (`pbt.ts`), formal invariant verification (`scripts/invariant-audit.ts`), and reproducible **>100x measured speedup benchmark** (`scripts/bench.ts`).

## 2. Goals, Non-Goals & Anti-Goals
- **Goals**:
  - Zero runtime dependencies (`dependencies: {}`). Pure TypeScript compiled via `tsc` to clean ES2022 modules (`dist/*.js`) committed for instant static GitHub Pages serving + GitHub Actions CI verification.
  - Real handwritten IEEE-754 / WASM 1.0 + Fixed-Width SIMD (`0xFD` prefix `f32x4.*`) binary bytecode emitter (`\0asm\x01\0\0\0`) with live hex disassembly inspector and static stack-balance verifier.
  - Real Jump-Flooding Algorithm (JFA) Signed Distance Field + 6-level Hierarchical Radiance Cascades 2D Global Illumination in WebGL2 (with deterministic CPU reference kernel for formal invariant audits and headless benchmarks).
  - Real-time modal acoustic resonator bank driven by fluid kinetic energy, enstrophy (mean squared vorticity), and radiant flux.
- **Non-Goals**:
  - 3D mesh import or external shader/asset fetching (100% procedural, zero network waterfall, offline-ready).
- **Anti-Goals**:
  - Generic SaaS marketing cards, boilerplate UI frameworks, fake benchmark numbers, or heavy bundler toolchains.

## 3. Visual & Optical Instrument Design System
Grounded in darkroom optical interferometry (Zeiss / Leica precision optical bench):
- **Palette**:
  - `Obsidian Vacuum` (`#050608`): Full-bleed darkroom optical floor for maximum radiance dynamic range.
  - `Optical Quartz` (`rgba(15, 18, 25, 0.78)` + `1px` specular border `#252C3B`): Peripheral floating micrometer bars.
  - `Tungsten Filament` (`#F4B860`): 3200K blackbody warm emission & active tool indicator.
  - `Cherenkov Cyan` (`#67C7F5`): 12000K plasma accent & WASM SIMD / X-Ray diagnostic telemetry.
  - `Silver Halide` (`#E7ECF4` / `#8C96A8` / `#555E70`): High-legibility darkroom typography.
- **Typography**:
  - UI: `"Inter", "HarmonyOS Sans SC", "PingFang SC", system-ui, sans-serif` (clean sentence-case labels, zero ALL-CAPS eyebrow clichés).
  - Telemetry / DSL / Hex Dump: `"JetBrains Mono", "Cascadia Mono", ui-monospace, monospace` with `tabular-nums`.
- **Layout**:
  - 100% viewport WebGL2 radiance canvas active on frame 1 (auto-seeded with colliding dual-spectrum plasma jets illuminating refractive crystal prisms and casting soft volumetric penumbrae).
  - Top bar: Brand mark + 4 curated optical experiments (`日珥棱镜` / `双缝谐振` / `黑洞吸积` / `焦散迷宫`) + live tabular µs/FPS telemetry & toggleable `内核与编译器` drawer trigger.
  - Bottom dock: 4 physical brush instruments (`发光流体` Plasma, `黑曜石遮体` Occluder, `水晶棱镜` Dielectric Prism, `引力涡源` Vortex Well) + spectral temperature slider + view modes (`全局光照` / `级联探针 X-Ray` / `SDF 等势场` / `流体旋度场`) + acoustic resonator toggle.

## 4. Core Subsystems & Mathematical Invariants
1. **`src/pbt.ts`**: Deterministic SplitMix32 PRNG + composable arbitraries with binary/structural **shrinking** (`forAll`).
2. **`src/wasm-jit.ts`**: Tokenizer → Pratt Parser → Algebraic Optimizer (Constant Folding) → Static Stack-Depth Verifier → Raw WASM Binary & `v128` SIMD (`f32x4`) Vectorized Emitter + Live Opcode Disassembler.
   - *Invariant W1 (Binary Validity)*: `WebAssembly.validate(bytes) === true` for all valid ASTs.
   - *Invariant W2 (Stack Balance)*: Abstract stack height never underflows and exits with height `1`.
   - *Invariant W3 (SIMD Differential Equivalence)*: `max |f_wasm_simd(x,y,t) - f_js_ref(x,y,t)| < 2e-3` over `[-2, 2]^2 × [0, 50]` (using minimax degree-7 Chebyshev/Estrin vector `sin`/`cos`).
   - *Invariant W4 (Total Safety on Division/Sqrt)*: Protected branchless SIMD division (`x / sign_safe(y, 1e-6)`) and clamped `sqrt(max(0, x))` guarantee **zero `NaN` or `±Infinity`** for arbitrary finite inputs!
3. **`src/fluid.ts`**: Flat contiguous `WebAssembly.Memory`-backed SoA Navier-Stokes solver (Semi-Lagrangian MacCormack/Bilinear advection, Vorticity Confinement, Red-Black Gauss-Seidel / Jacobi divergence-free projection, WASM-SIMD batch field injection) + textbook OOP baseline for benchmark verification.
   - *Invariant F1 (Finiteness & Boundedness)*: Finite inputs produce strictly finite velocity, pressure, and non-negative RGB radiance (`r,g,b >= 0`, zero `NaN`/`Inf`).
   - *Invariant F2 (Obstacle Impermeability)*: Velocity inside solid obstacle cells equals `(0, 0)` after every step.
   - *Invariant F3 (Incompressibility Reduction)*: Pressure projection strictly decreases discrete $L_2$ velocity divergence $\|\nabla \cdot u\|_2$.
   - *Invariant F4 (Passive Decay Monotonicity)*: With zero external source injection and dissipation $\gamma \le 1$, total radiant energy $\sum (r+g+b)$ is monotonically non-increasing.
4. **`src/radiance.ts`**: Jump-Flood Euclidean SDF + Hierarchical Radiance Cascades (`C` levels, geometric ray-interval partitioning `[t_c, t_{c+1}]`) in both CPU reference kernel and WebGL2 multi-pass FBO shader pipeline.
   - *Invariant R1 (Cascade Interval Partition Completeness)*: Ray intervals $[t_0, t_1], [t_1, t_2], \dots, [t_{C-1}, t_C]$ form a contiguous, non-overlapping partition of $[0, R_{\max}]$ with $t_0 = 0$ and $t_c = b \cdot (4^c - 1)$ (or $r_0 (2^c - 1)$).
   - *Invariant R2 (Radiometric Non-Negativity & Zero-Source Silence)*: Zero scene emission yields exact `0` radiance everywhere; non-negative emission yields non-negative radiance everywhere.
   - *Invariant R3 (Occlusion Shadow Monotonicity)*: Inserting an opaque blocker between emitter and receiver strictly reduces or preserves received radiance ($L_{\text{occluded}} \le L_{\text{free}} + \epsilon$).
5. **`src/audio.ts`**: 8-mode physical harmonic resonator bank + vortex breath synthesizer mapped continuously from fluid kinetic energy & enstrophy.
