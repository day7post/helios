/**
 * Zero-Allocation SoA Incompressible Navier-Stokes Solver with RB-SOR Projection,
 * Vorticity Confinement, Optical Materials, and WASM-SIMD Streamfunction Coupling.
 */
export const MAT_VACUUM = 0;
export const MAT_OCCLUDER = 1;
export const MAT_PRISM = 2;
const MAX_SPEED = 48.0;
const MAX_RAD = 12.0;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
export class FluidGrid {
    width;
    height;
    size;
    arena;
    vx;
    vy;
    vxTmp;
    vyTmp;
    pressure;
    divergence;
    curl;
    r;
    g;
    b;
    rTmp;
    gTmp;
    bTmp;
    fieldBuf;
    material;
    rgbaEmitPack;
    rgbaDiagPack;
    vortices = [];
    constructor(width, height) {
        this.width = width;
        this.height = height;
        this.size = width * height;
        const bytes = this.size * 4;
        this.arena = new ArrayBuffer(bytes * 14);
        const p = Array.from({ length: 14 }, (_, k) => new Float32Array(this.arena, k * bytes, this.size));
        this.vx = p[0];
        this.vy = p[1];
        this.vxTmp = p[2];
        this.vyTmp = p[3];
        this.pressure = p[4];
        this.divergence = p[5];
        this.curl = p[6];
        this.r = p[7];
        this.g = p[8];
        this.b = p[9];
        this.rTmp = p[10];
        this.gTmp = p[11];
        this.bTmp = p[12];
        this.fieldBuf = p[13];
        this.material = new Uint8Array(this.size);
        this.rgbaEmitPack = new Uint8Array(this.size * 4);
        this.rgbaDiagPack = new Uint8Array(this.size * 4);
    }
    clear(clearMaterials = true) {
        new Float32Array(this.arena).fill(0);
        if (clearMaterials) {
            this.material.fill(MAT_VACUUM);
            this.vortices = [];
        }
        this.packTextures();
    }
    splatPlasma(nx, ny, dx, dy, radiusNorm, color, forceScale = 1) {
        if (!Number.isFinite(nx + ny + dx + dy + radiusNorm))
            return;
        const W = this.width, H = this.height;
        const cx = clamp(nx, 0, 1) * (W - 1), cy = clamp(ny, 0, 1) * (H - 1);
        const rad = Math.max(1.5, radiusNorm * Math.min(W, H)), invR2 = 1 / (rad * rad);
        const x0 = Math.max(1, Math.floor(cx - rad * 2)), x1 = Math.min(W - 2, Math.ceil(cx + rad * 2));
        const y0 = Math.max(1, Math.floor(cy - rad * 2)), y1 = Math.min(H - 2, Math.ceil(cy + rad * 2));
        const fx = clamp(dx * forceScale, -MAX_SPEED, MAX_SPEED), fy = clamp(dy * forceScale, -MAX_SPEED, MAX_SPEED);
        const [cr, cg, cb] = [Math.max(0, color[0]), Math.max(0, color[1]), Math.max(0, color[2])];
        for (let y = y0; y <= y1; y++) {
            const oy2 = (y - cy) * (y - cy), row = y * W;
            for (let x = x0; x <= x1; x++) {
                const idx = row + x;
                if (this.material[idx] === MAT_OCCLUDER)
                    continue;
                const w = Math.exp(-((x - cx) * (x - cx) + oy2) * invR2);
                if (w < 1e-3)
                    continue;
                this.vx[idx] = clamp(this.vx[idx] + fx * w, -MAX_SPEED, MAX_SPEED);
                this.vy[idx] = clamp(this.vy[idx] + fy * w, -MAX_SPEED, MAX_SPEED);
                this.r[idx] = Math.min(MAX_RAD, this.r[idx] + cr * w);
                this.g[idx] = Math.min(MAX_RAD, this.g[idx] + cg * w);
                this.b[idx] = Math.min(MAX_RAD, this.b[idx] + cb * w);
            }
        }
    }
    paintMaterial(nx, ny, radiusNorm, mat) {
        const W = this.width, H = this.height;
        const cx = clamp(nx, 0, 1) * (W - 1), cy = clamp(ny, 0, 1) * (H - 1);
        const rad = Math.max(1.2, radiusNorm * Math.min(W, H)), r2 = rad * rad;
        const x0 = Math.max(1, Math.floor(cx - rad)), x1 = Math.min(W - 2, Math.ceil(cx + rad));
        const y0 = Math.max(1, Math.floor(cy - rad)), y1 = Math.min(H - 2, Math.ceil(cy + rad));
        for (let y = y0; y <= y1; y++) {
            const oy2 = (y - cy) * (y - cy), row = y * W;
            for (let x = x0; x <= x1; x++) {
                if ((x - cx) * (x - cx) + oy2 <= r2) {
                    const idx = row + x;
                    this.material[idx] = mat;
                    if (mat === MAT_OCCLUDER)
                        this.vx[idx] = this.vy[idx] = this.r[idx] = this.g[idx] = this.b[idx] = 0;
                }
            }
        }
    }
    paintSegmentMaterial(x0, y0, x1, y1, r, mat) {
        const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / Math.max(0.004, r * 0.45)));
        for (let i = 0; i <= steps; i++)
            this.paintMaterial(x0 + ((x1 - x0) * i) / steps, y0 + ((y1 - y0) * i) / steps, r, mat);
    }
    applyWasmField(compiled, t, strength, dt) {
        const W = this.width, H = this.height, fb = this.fieldBuf, mat = this.material, vx = this.vx, vy = this.vy;
        compiled.evalGridSIMD(fb, W, H, t);
        const s = strength * dt * 0.5;
        for (let y = 1; y < H - 1; y++) {
            const row = y * W;
            for (let x = 1; x < W - 1; x++) {
                const i = row + x;
                if (mat[i] === MAT_OCCLUDER)
                    continue;
                const dx = fb[i + 1] - fb[i - 1], dy = fb[i + W] - fb[i - W];
                if (Number.isFinite(dx + dy)) {
                    vx[i] = clamp(vx[i] + dy * s, -MAX_SPEED, MAX_SPEED);
                    vy[i] = clamp(vy[i] - dx * s, -MAX_SPEED, MAX_SPEED);
                }
            }
        }
    }
    computeDivergenceL2() {
        const W = this.width, H = this.height, mat = this.material, vx = this.vx, vy = this.vy;
        let sumSq = 0;
        for (let y = 1; y < H - 1; y++) {
            const row = y * W;
            for (let x = 1; x < W - 1; x++) {
                const i = row + x;
                if (mat[i] === MAT_OCCLUDER)
                    continue;
                const vr = x === W - 2 || mat[i + 1] === MAT_OCCLUDER ? 0 : vx[i + 1];
                const vl = x === 1 || mat[i - 1] === MAT_OCCLUDER ? 0 : vx[i - 1];
                const vt = y === H - 2 || mat[i + W] === MAT_OCCLUDER ? 0 : vy[i + W];
                const vb = y === 1 || mat[i - W] === MAT_OCCLUDER ? 0 : vy[i - W];
                const d = 0.5 * (vr - vl + vt - vb);
                sumSq += d * d;
            }
        }
        return Math.sqrt(sumSq);
    }
    project(iterations = 18) {
        const W = this.width, H = this.height, mat = this.material, vx = this.vx, vy = this.vy, p = this.pressure, div = this.divergence;
        this.enforceBoundaries();
        for (let y = 1; y < H - 1; y++) {
            const row = y * W;
            for (let x = 1; x < W - 1; x++) {
                const i = row + x;
                if (mat[i] === MAT_OCCLUDER) {
                    div[i] = p[i] = vx[i] = vy[i] = 0;
                    continue;
                }
                const vr = x === W - 2 || mat[i + 1] === MAT_OCCLUDER ? 0 : vx[i + 1];
                const vl = x === 1 || mat[i - 1] === MAT_OCCLUDER ? 0 : vx[i - 1];
                const vt = y === H - 2 || mat[i + W] === MAT_OCCLUDER ? 0 : vy[i + W];
                const vb = y === 1 || mat[i - W] === MAT_OCCLUDER ? 0 : vy[i - W];
                div[i] = -0.5 * (vr - vl + vt - vb);
                p[i] *= 0.5;
            }
        }
        // Red-Black Successive Over-Relaxation (omega = 1.72) with Neumann walls
        for (let it = 0; it < iterations; it++) {
            for (let color = 0; color < 2; color++) {
                for (let y = 1; y < H - 1; y++) {
                    const row = y * W;
                    for (let x = 1 + ((y + color) & 1); x < W - 1; x += 2) {
                        const i = row + x;
                        if (mat[i] === MAT_OCCLUDER)
                            continue;
                        const pc = p[i];
                        const pr = x === W - 2 || mat[i + 1] === MAT_OCCLUDER ? pc : p[i + 1];
                        const pl = x === 1 || mat[i - 1] === MAT_OCCLUDER ? pc : p[i - 1];
                        const pt = y === H - 2 || mat[i + W] === MAT_OCCLUDER ? pc : p[i + W];
                        const pb = y === 1 || mat[i - W] === MAT_OCCLUDER ? pc : p[i - W];
                        p[i] = pc + 1.72 * ((div[i] + pl + pr + pb + pt) * 0.25 - pc);
                    }
                }
            }
        }
        for (let y = 1; y < H - 1; y++) {
            const row = y * W;
            for (let x = 1; x < W - 1; x++) {
                const i = row + x;
                if (mat[i] === MAT_OCCLUDER) {
                    vx[i] = vy[i] = 0;
                    continue;
                }
                const pc = p[i];
                const pr = x === W - 2 || mat[i + 1] === MAT_OCCLUDER ? pc : p[i + 1];
                const pl = x === 1 || mat[i - 1] === MAT_OCCLUDER ? pc : p[i - 1];
                const pt = y === H - 2 || mat[i + W] === MAT_OCCLUDER ? pc : p[i + W];
                const pb = y === 1 || mat[i - W] === MAT_OCCLUDER ? pc : p[i - W];
                let ux = clamp(vx[i] - 0.5 * (pr - pl), -MAX_SPEED, MAX_SPEED);
                let uy = clamp(vy[i] - 0.5 * (pt - pb), -MAX_SPEED, MAX_SPEED);
                if ((x === W - 2 || mat[i + 1] === MAT_OCCLUDER) && ux > 0)
                    ux = 0;
                if ((x === 1 || mat[i - 1] === MAT_OCCLUDER) && ux < 0)
                    ux = 0;
                if ((y === H - 2 || mat[i + W] === MAT_OCCLUDER) && uy > 0)
                    uy = 0;
                if ((y === 1 || mat[i - W] === MAT_OCCLUDER) && uy < 0)
                    uy = 0;
                vx[i] = ux;
                vy[i] = uy;
            }
        }
        this.enforceBoundaries();
    }
    enforceBoundaries() {
        const W = this.width, H = this.height, top = (H - 1) * W;
        for (let x = 0; x < W; x++)
            this.vx[x] = this.vy[x] = this.vx[top + x] = this.vy[top + x] = 0;
        for (let y = 0; y < H; y++)
            this.vx[y * W] = this.vy[y * W] = this.vx[y * W + W - 1] = this.vy[y * W + W - 1] = 0;
    }
    applyVorticityAndWells(dt, vort) {
        const W = this.width, H = this.height, vx = this.vx, vy = this.vy, curl = this.curl, mat = this.material;
        for (let y = 1; y < H - 1; y++) {
            const row = y * W;
            for (let x = 1; x < W - 1; x++) {
                const i = row + x;
                curl[i] = 0.5 * (vy[i + 1] - vy[i - 1] - (vx[i + W] - vx[i - W]));
            }
        }
        for (let y = 2; y < H - 2; y++) {
            const row = y * W;
            for (let x = 2; x < W - 2; x++) {
                const i = row + x;
                if (mat[i] === MAT_OCCLUDER)
                    continue;
                const dx = Math.abs(curl[i + 1]) - Math.abs(curl[i - 1]);
                const dy = Math.abs(curl[i + W]) - Math.abs(curl[i - W]);
                const inv = (dt * vort * curl[i]) / (Math.sqrt(dx * dx + dy * dy) + 1e-5);
                vx[i] = clamp(vx[i] + dy * inv, -MAX_SPEED, MAX_SPEED);
                vy[i] = clamp(vy[i] - dx * inv, -MAX_SPEED, MAX_SPEED);
            }
        }
        for (const w of this.vortices) {
            const wx = w.x * (W - 1), wy = w.y * (H - 1);
            for (let y = 1; y < H - 1; y++) {
                const dy = y - wy, row = y * W;
                for (let x = 1; x < W - 1; x++) {
                    const i = row + x;
                    if (mat[i] === MAT_OCCLUDER)
                        continue;
                    const dx = x - wx, r2 = dx * dx + dy * dy + 16;
                    const s = (dt * 18) / (r2 * Math.sqrt(r2));
                    vx[i] = clamp(vx[i] + s * (-dy * w.swirl - dx * w.pull), -MAX_SPEED, MAX_SPEED);
                    vy[i] = clamp(vy[i] + s * (dx * w.swirl - dy * w.pull), -MAX_SPEED, MAX_SPEED);
                }
            }
        }
    }
    advectAll(dtScale, velDiss, dyeDiss) {
        const W = this.width, H = this.height, mat = this.material;
        const vx = this.vx, vy = this.vy, vxO = this.vxTmp, vyO = this.vyTmp;
        const r = this.r, g = this.g, b = this.b, rO = this.rTmp, gO = this.gTmp, bO = this.bTmp;
        const maxX = W - 1.5, maxY = H - 1.5;
        vxO.fill(0);
        vyO.fill(0);
        rO.fill(0);
        gO.fill(0);
        bO.fill(0);
        for (let y = 1; y < H - 1; y++) {
            const row = y * W;
            for (let x = 1; x < W - 1; x++) {
                const i = row + x;
                if (mat[i] === MAT_OCCLUDER)
                    continue;
                const sx = clamp(x - dtScale * vx[i], 0.5, maxX), sy = clamp(y - dtScale * vy[i], 0.5, maxY);
                const i0 = sx | 0, j0 = sy | 0, tx = sx - i0, ty = sy - j0, ox = 1 - tx, oy = 1 - ty;
                const k = j0 * W + i0, w00 = ox * oy, w10 = tx * oy, w01 = ox * ty, w11 = tx * ty;
                vxO[i] = (w00 * vx[k] + w10 * vx[k + 1] + w01 * vx[k + W] + w11 * vx[k + W + 1]) * velDiss;
                vyO[i] = (w00 * vy[k] + w10 * vy[k + 1] + w01 * vy[k + W] + w11 * vy[k + W + 1]) * velDiss;
                rO[i] = Math.max(0, (w00 * r[k] + w10 * r[k + 1] + w01 * r[k + W] + w11 * r[k + W + 1]) * dyeDiss);
                gO[i] = Math.max(0, (w00 * g[k] + w10 * g[k + 1] + w01 * g[k + W] + w11 * g[k + W + 1]) * dyeDiss);
                bO[i] = Math.max(0, (w00 * b[k] + w10 * b[k + 1] + w01 * b[k + W] + w11 * b[k + W + 1]) * dyeDiss);
            }
        }
        [this.vx, this.vxTmp, this.vy, this.vyTmp, this.r, this.rTmp, this.g, this.gTmp, this.b, this.bTmp] =
            [vxO, vx, vyO, vy, rO, r, gO, g, bO, b];
    }
    packTextures() {
        const W = this.width, H = this.height, emit = this.rgbaEmitPack, diag = this.rgbaDiagPack;
        let ke = 0, enst = 0, flux = 0, wx = 0, wy = 0;
        for (let y = 0; y < H; y++) {
            const row = y * W;
            for (let x = 0; x < W; x++) {
                const i = row + x, p4 = i << 2, m = this.material[i];
                const ux = this.vx[i], uy = this.vy[i], om = this.curl[i];
                const cr = this.r[i], cg = this.g[i], cb = this.b[i], lum = cr + cg + cb;
                const sp2 = ux * ux + uy * uy;
                ke += 0.5 * sp2;
                enst += 0.5 * om * om;
                flux += lum;
                wx += lum * x;
                wy += lum * y;
                emit[p4] = Math.min(255, ((cr / (1 + cr * 0.22)) * 128) | 0);
                emit[p4 + 1] = Math.min(255, ((cg / (1 + cg * 0.22)) * 128) | 0);
                emit[p4 + 2] = Math.min(255, ((cb / (1 + cb * 0.22)) * 128) | 0);
                emit[p4 + 3] = m === MAT_OCCLUDER ? 255 : m === MAT_PRISM ? 128 : 0;
                diag[p4] = clamp((128 + ux * 6) | 0, 0, 255);
                diag[p4 + 1] = clamp((128 + uy * 6) | 0, 0, 255);
                diag[p4 + 2] = clamp((128 + om * 24) | 0, 0, 255);
                diag[p4 + 3] = clamp((Math.sqrt(sp2) * 14) | 0, 0, 255);
            }
        }
        return { kineticEnergy: ke / this.size, enstrophy: enst / this.size, radiantFlux: flux, centroidX: flux > 1e-4 ? wx / (flux * W) : 0.5, centroidY: flux > 1e-4 ? wy / (flux * H) : 0.5 };
    }
    step(dt = 1 / 60, opts = {}) {
        const sdt = clamp(Number.isFinite(dt) ? dt : 1 / 60, 1e-4, 0.05), pIters = opts.pressureIterations ?? 16;
        this.applyVorticityAndWells(sdt, opts.vorticity ?? 11.5);
        this.project(pIters);
        this.advectAll(sdt * 26.0, opts.velocityDissipation ?? 0.991, opts.dyeDissipation ?? 0.964);
        this.project(pIters);
        return this.packTextures();
    }
}
class Vec2Obj {
    x;
    y;
    constructor(x, y) { this.x = x; this.y = y; }
    add(o) { return new Vec2Obj(this.x + o.x, this.y + o.y); }
    scale(s) { return new Vec2Obj(this.x * s, this.y * s); }
}
export class NaiveOOPFluidBaseline {
    width;
    height;
    grid;
    constructor(width, height) {
        this.width = width;
        this.height = height;
        this.grid = Array.from({ length: height }, () => Array.from({ length: width }, () => ({ vel: new Vec2Obj(0, 0), pressure: 0, rgb: [0, 0, 0], solid: false })));
    }
    cell(x, y) { return this.grid[clamp(y, 0, this.height - 1)][clamp(x, 0, this.width - 1)]; }
    stepWithFormula(fn, t, dt = 1 / 60) {
        const W = this.width, H = this.height, dx = 2 / W, dy = 2 / H;
        for (let y = 1; y < H - 1; y++)
            for (let x = 1; x < W - 1; x++) {
                const nx = ((x + 0.5) / W) * 2 - 1, ny = ((y + 0.5) / H) * 2 - 1, c = this.cell(x, y);
                c.vel = c.vel.add(new Vec2Obj(fn(nx, ny + dy, t) - fn(nx, ny - dy, t), -(fn(nx + dx, ny, t) - fn(nx - dx, ny, t))).scale(dt * 2));
            }
        for (let it = 0; it < 16; it++) {
            const nextP = this.grid.map((row, y) => row.map((c, x) => x === 0 || y === 0 || x === W - 1 || y === H - 1 || c.solid ? 0
                : (-0.5 * (this.cell(x + 1, y).vel.x - this.cell(x - 1, y).vel.x + this.cell(x, y + 1).vel.y - this.cell(x, y - 1).vel.y) +
                    this.cell(x - 1, y).pressure + this.cell(x + 1, y).pressure + this.cell(x, y - 1).pressure + this.cell(x, y + 1).pressure) * 0.25));
            for (let y = 1; y < H - 1; y++)
                for (let x = 1; x < W - 1; x++)
                    this.grid[y][x].pressure = nextP[y][x];
        }
        let flux = 0;
        this.grid = this.grid.map((row, y) => row.map((c, x) => {
            if (x === 0 || y === 0 || x === W - 1 || y === H - 1 || c.solid)
                return c;
            const sx = clamp(x - dt * 26 * c.vel.x, 0.5, W - 1.5), sy = clamp(y - dt * 26 * c.vel.y, 0.5, H - 1.5);
            const i0 = sx | 0, j0 = sy | 0, tx = sx - i0, ty = sy - j0;
            const [c00, c10, c01, c11] = [this.cell(i0, j0), this.cell(i0 + 1, j0), this.cell(i0, j0 + 1), this.cell(i0 + 1, j0 + 1)];
            const vel = c00.vel.scale((1 - tx) * (1 - ty)).add(c10.vel.scale(tx * (1 - ty))).add(c01.vel.scale((1 - tx) * ty)).add(c11.vel.scale(tx * ty)).scale(0.99);
            const rgb = [0, 1, 2].map((k) => (c00.rgb[k] * (1 - tx) * (1 - ty) + c10.rgb[k] * tx * (1 - ty) + c01.rgb[k] * (1 - tx) * ty + c11.rgb[k] * tx * ty) * 0.964);
            flux += rgb[0] + rgb[1] + rgb[2];
            return { vel, pressure: c.pressure, rgb, solid: false };
        }));
        return flux;
    }
}
