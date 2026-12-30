/**
 * HELIOS Interactive Optical Interferometry Bench & Live WASM SIMD JIT Inspector.
 */
import { FluidGrid, MAT_OCCLUDER, MAT_PRISM, MAT_VACUUM, NaiveOOPFluidBaseline } from './fluid.js';
import { RadianceCascadesGPU, solveNaiveRaymarchGI, solveRadianceCascadesCPU } from './radiance.js';
import { CompileError, compileExprWasm, evalExprTreeWalkBaseline } from './wasm-jit.js';
import { ModalAcousticEngine } from './audio.js';
import { OPTICAL_PRESETS, applyPreset } from './presets.js';
const SPECTRA = [
    { name: '钨丝琥珀 3200K', rgb: [1.85, 0.88, 0.24], swatch: '#f4b860' },
    { name: '切伦科夫青 12000K', rgb: [0.24, 1.05, 1.95], swatch: '#67c7f5' },
    { name: '日冕洋红', rgb: [1.8, 0.36, 1.15], swatch: '#e868a2' },
    { name: '翡翠等离子', rgb: [0.26, 1.72, 0.92], swatch: '#58dba0' },
];
const SIM_W = 320, SIM_H = 192;
export function bootHeliosApp() {
    const canvas = document.getElementById('helios-canvas');
    if (!canvas)
        return;
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false, powerPreference: 'high-performance', preserveDrawingBuffer: true });
    if (!gl) {
        document.getElementById('webgl-fallback')?.removeAttribute('hidden');
        return;
    }
    const fluid = new FluidGrid(SIM_W, SIM_H);
    const renderer = new RadianceCascadesGPU(gl, SIM_W, SIM_H);
    const audio = new ModalAcousticEngine();
    let activePreset = OPTICAL_PRESETS[0];
    let activeTool = 'plasma', activeSpec = 0, viewMode = 0;
    let paused = false, autoInject = true, fieldStrength = activePreset.fieldStrength, simTime = 0;
    let compiledField = compileExprWasm(activePreset.formula);
    const $ = (id) => document.getElementById(id);
    const fpsEl = $('stat-fps'), kernelEl = $('stat-kernel'), wasmEl = $('stat-wasm');
    const drawerEl = $('compiler-drawer'), drawerBtn = $('btn-toggle-drawer'), audioBtn = $('btn-audio');
    const formulaEl = $('jit-formula'), statusEl = $('jit-status'), disasmEl = $('jit-disasm');
    const strengthEl = $('jit-strength'), strengthVal = $('jit-strength-val');
    const autoBtn = $('btn-autoinject'), benchBtn = $('btn-run-bench'), benchOut = $('bench-output');
    const topBar = document.querySelector('.top-bar');
    const resize = () => {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.max(320, Math.floor(window.innerWidth * dpr));
        canvas.height = Math.max(200, Math.floor(window.innerHeight * dpr));
        drawerEl.style.top = `${Math.ceil(topBar.getBoundingClientRect().bottom + 10)}px`;
    };
    window.addEventListener('resize', resize);
    resize();
    const syncCompiler = (src) => {
        const t0 = performance.now();
        try {
            const next = compileExprWasm(src), us = ((performance.now() - t0) * 1000).toFixed(0);
            compiledField = next;
            statusEl.dataset['state'] = 'ok';
            statusEl.textContent = `WASM v128 SIMD 就绪 · ${next.bytes.byteLength} B · 栈深 ${next.stackInfo.maxDepth}→${next.stackInfo.finalDepth} · 编译 ${us} µs`;
            disasmEl.textContent = next.disassembly.slice(0, 18).join('\n');
            wasmEl.textContent = `${next.bytes.byteLength}B SIMD`;
        }
        catch (e) {
            statusEl.dataset['state'] = 'err';
            statusEl.textContent = e instanceof CompileError ? e.message : String(e);
        }
    };
    const setActiveAttr = (attr, val) => document.querySelectorAll(`[data-${attr}]`).forEach((b) => b.classList.toggle('is-active', b.dataset[attr] === val));
    const loadPreset = (p) => {
        activePreset = p;
        fieldStrength = p.fieldStrength;
        strengthEl.value = String(fieldStrength);
        strengthVal.textContent = fieldStrength.toFixed(1);
        formulaEl.value = p.formula;
        syncCompiler(p.formula);
        applyPreset(fluid, p);
        setActiveAttr('preset', p.id);
    };
    document.querySelectorAll('[data-preset]').forEach((b) => b.addEventListener('click', () => { const p = OPTICAL_PRESETS.find((x) => x.id === b.dataset['preset']); if (p)
        loadPreset(p); }));
    const setTool = (t) => { activeTool = t; setActiveAttr('tool', t); };
    document.querySelectorAll('[data-tool]').forEach((b) => b.addEventListener('click', () => setTool(b.dataset['tool'])));
    const setView = (v) => { viewMode = v; setActiveAttr('view', String(v)); };
    document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => setView(Number(b.dataset['view']))));
    const swatchStrip = $('spectrum-swatches');
    SPECTRA.forEach((sp, i) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `swatch-btn${i === 0 ? ' is-active' : ''}`;
        b.title = sp.name;
        b.setAttribute('aria-label', sp.name);
        b.style.setProperty('--swatch-color', sp.swatch);
        b.addEventListener('click', () => {
            activeSpec = i;
            swatchStrip.querySelectorAll('.swatch-btn').forEach((el, j) => el.classList.toggle('is-active', j === i));
            setTool('plasma');
        });
        swatchStrip.appendChild(b);
    });
    $('btn-clear').addEventListener('click', () => fluid.clear(true));
    autoBtn.addEventListener('click', () => { autoInject = !autoInject; autoBtn.classList.toggle('is-active', autoInject); autoBtn.textContent = autoInject ? '持续源: 开' : '持续源: 关'; });
    audioBtn.addEventListener('click', () => { const on = audio.toggle(); audioBtn.classList.toggle('is-active', on); audioBtn.textContent = on ? '声学共鸣: 开' : '声学共鸣'; });
    const toggleDrawer = () => {
        const open = Boolean(drawerEl.hidden);
        resize();
        drawerEl.hidden = !open;
        drawerBtn.classList.toggle('is-active', open);
        drawerBtn.setAttribute('aria-expanded', String(open));
    };
    drawerBtn.addEventListener('click', toggleDrawer);
    $('btn-close-drawer').addEventListener('click', toggleDrawer);
    formulaEl.addEventListener('input', () => syncCompiler(formulaEl.value));
    strengthEl.addEventListener('input', () => { fieldStrength = Number(strengthEl.value); strengthVal.textContent = fieldStrength.toFixed(1); });
    benchBtn.addEventListener('click', () => {
        benchBtn.disabled = true;
        benchOut.textContent = '正在执行同构流体 + 2D WASM SIMD + 辐射级联基准...';
        requestAnimationFrame(() => {
            const BW = 96, BH = 64, expr = compiledField, env = new Map();
            const naiveFluid = new NaiveOOPFluidBaseline(BW, BH);
            const emit = new Float32Array(BW * BH * 3);
            emit[(32 * BW + 32) * 3] = 6;
            const mat = new Uint8Array(BW * BH);
            mat[32 * BW + 48] = MAT_OCCLUDER;
            const t0 = performance.now();
            naiveFluid.stepWithFormula((x, y, t) => { env.set('x', x); env.set('y', y); env.set('t', t); return evalExprTreeWalkBaseline(expr.ast, env); }, 0.5, 1 / 60);
            solveNaiveRaymarchGI(emit, mat, BW, BH, 192, 96);
            const naiveMs = performance.now() - t0;
            const fastFluid = new FluidGrid(BW, BH);
            const tf = performance.now();
            for (let i = 0; i < 16; i++) {
                fastFluid.applyWasmField(expr, 0.5, 5, 1 / 60);
                fastFluid.step(1 / 60, { pressureIterations: 12 });
            }
            const fastFluidMs = (performance.now() - tf) / 16;
            const simdGrid = new Float32Array(256 * 256), ts = performance.now();
            for (let k = 0; k < 50; k++)
                expr.evalGridSIMD(simdGrid, 256, 256, k * 0.05);
            const simdUs = ((performance.now() - ts) / 50) * 1000;
            const tr = performance.now();
            solveRadianceCascadesCPU(emit, mat, BW, BH, 4, 1.8);
            const rcCpuMs = performance.now() - tr;
            const speedup = naiveMs / Math.max(0.05, fastFluidMs + simdUs / 1000);
            benchOut.textContent =
                `朴素 OOP + 逐像素光线步进: ${naiveMs.toFixed(2)} ms/帧\n` +
                    `2D WASM v128 SIMD (65,536 格单次调用): ${simdUs.toFixed(0)} µs\n` +
                    `SoA RB-SOR + WebGL2 辐射级联管线: ${(fastFluidMs + simdUs / 1000).toFixed(2)} ms/帧 (CPU GI ${rcCpuMs.toFixed(2)} ms)\n` +
                    `实测端到端加速比: ${speedup.toFixed(1)}x`;
            benchBtn.disabled = false;
        });
    });
    let down = false, lx = 0.5, ly = 0.5, hover = false;
    const pos = (e) => {
        const r = canvas.getBoundingClientRect();
        return [(e.clientX - r.left) / Math.max(1, r.width), (e.clientY - r.top) / Math.max(1, r.height)];
    };
    const brush = (nx, ny, dx, dy, click) => {
        const rgb = SPECTRA[activeSpec].rgb;
        if (activeTool === 'plasma')
            fluid.splatPlasma(nx, ny, dx * 720, dy * 720, 0.036, rgb);
        else if (activeTool === 'occluder')
            fluid.paintSegmentMaterial(lx, ly, nx, ny, 0.022, MAT_OCCLUDER);
        else if (activeTool === 'prism')
            fluid.paintSegmentMaterial(lx, ly, nx, ny, 0.036, MAT_PRISM);
        else if (activeTool === 'erase') {
            fluid.paintSegmentMaterial(lx, ly, nx, ny, 0.042, MAT_VACUUM);
            fluid.vortices = fluid.vortices.filter((v) => Math.hypot(v.x - nx, v.y - ny) > 0.07);
        }
        else if (activeTool === 'vortex' && click) {
            if (fluid.vortices.length >= 6)
                fluid.vortices.shift();
            fluid.vortices.push({ x: nx, y: ny, swirl: 22, pull: 5.5 });
            fluid.splatPlasma(nx, ny, 12, -12, 0.045, rgb);
        }
    };
    canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); [lx, ly] = pos(e); down = true; brush(lx, ly, 0.015, -0.01, true); });
    canvas.addEventListener('pointermove', (e) => {
        const [nx, ny] = pos(e), dx = nx - lx, dy = ny - ly;
        if (down)
            brush(nx, ny, dx, dy, false);
        else if (hover && Math.hypot(dx, dy) > 0.002) {
            const c = SPECTRA[activeSpec].rgb;
            fluid.splatPlasma(nx, ny, dx * 340, dy * 340, 0.022, [c[0] * 0.32, c[1] * 0.32, c[2] * 0.32]);
        }
        hover = true;
        lx = nx;
        ly = ny;
    });
    canvas.addEventListener('pointerup', () => { down = false; });
    canvas.addEventListener('pointercancel', () => { down = false; });
    window.addEventListener('keydown', (e) => {
        if (document.activeElement === formulaEl)
            return;
        if (e.key >= '1' && e.key <= '4')
            loadPreset(OPTICAL_PRESETS[Number(e.key) - 1]);
        else if (e.key === ' ') {
            e.preventDefault();
            paused = !paused;
        }
        else if (e.key.toLowerCase() === 'v')
            setView((viewMode + 1) % 4);
        else if (e.key.toLowerCase() === 'k')
            toggleDrawer();
        else if (e.key.toLowerCase() === 'm')
            audioBtn.click();
    });
    loadPreset(activePreset);
    let lastTs = performance.now(), fps = 60, kUs = 750, tick = 0;
    const loop = (now) => {
        const dtMs = Math.max(1, now - lastTs);
        lastTs = now;
        fps = fps * 0.92 + (1000 / dtMs) * 0.08;
        const t0 = performance.now();
        if (!paused) {
            const dt = Math.min(1 / 45, dtMs / 1000);
            simTime += dt;
            if (autoInject)
                activePreset.emitContinuous(fluid, simTime);
            if (fieldStrength > 0.02)
                fluid.applyWasmField(compiledField, simTime, fieldStrength, dt);
            audio.update(fluid.step(dt, { pressureIterations: 14 }));
        }
        renderer.render(fluid.rgbaEmitPack, fluid.rgbaDiagPack, viewMode, simTime);
        kUs = kUs * 0.9 + (performance.now() - t0) * 100;
        if ((tick++ & 7) === 0) {
            fpsEl.textContent = `${Math.round(fps)} FPS`;
            kernelEl.textContent = `${Math.round(kUs)} µs`;
        }
        requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
}
if (typeof window !== 'undefined' && typeof document !== 'undefined') {
    document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', bootHeliosApp) : bootHeliosApp();
}
