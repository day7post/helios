/**
 * Unified Data-Driven Expression DSL -> Raw WebAssembly 1.0 + v128 SIMD Binary Compiler.
 * Emits both scalar f32 (`evalPoint`) and zero-boundary-overhead 2D f32x4 SIMD (`evalGrid2DSIMD`)
 * from a single polymorphic backend instruction table.
 */
import { arbFloat, arbOneOf } from './pbt.js';
export class CompileError extends Error {
    offset;
    constructor(message, offset = 0) { super(`CompileError at char ${offset}: ${message}`); this.name = 'CompileError'; this.offset = offset; }
}
const FUNC_ARITY = { sin: 1, cos: 1, abs: 1, sqrt: 1, tanh: 1, min: 2, max: 2, hypot: 2 };
const CONSTANTS = { pi: Math.PI, tau: Math.PI * 2, e: Math.E };
const TRIG_LIMIT = 262144;
const INV_TAU = 1 / (Math.PI * 2);
const CW = [6.25, 0.03125, 63 / 32768, 2 * Math.PI - 6.25 - 0.03125 - 63 / 32768];
const TOK_RE = /\s+|(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|([+\-*/])|(\()|(\))|(,)|(.)/gy;
function tokenize(src) {
    const out = [];
    TOK_RE.lastIndex = 0;
    for (let m; (m = TOK_RE.exec(src)) !== null;) {
        const pos = m.index;
        if (m[1] !== undefined) {
            const num = Number(m[1]);
            if (!Number.isFinite(num))
                throw new CompileError(`Invalid number '${m[1]}'`, pos);
            out.push({ type: 'num', text: m[1], num, pos });
        }
        else if (m[2] !== undefined)
            out.push({ type: 'id', text: m[2], pos });
        else if (m[3] !== undefined)
            out.push({ type: 'op', text: m[3], pos });
        else if (m[4] !== undefined)
            out.push({ type: 'lp', text: '(', pos });
        else if (m[5] !== undefined)
            out.push({ type: 'rp', text: ')', pos });
        else if (m[6] !== undefined)
            out.push({ type: 'comma', text: ',', pos });
        else if (m[7] !== undefined)
            throw new CompileError(`Unexpected character '${m[7]}'`, pos);
    }
    out.push({ type: 'eof', text: '', pos: src.length });
    return out;
}
export function parseExpr(source) {
    const toks = tokenize(source);
    let cur = 0;
    const primary = () => {
        const t = toks[cur++];
        if (t.type === 'num')
            return { kind: 'num', value: Math.fround(t.num) };
        if (t.type === 'op' && (t.text === '-' || t.text === '+')) {
            const arg = expr(30);
            return t.text === '-' ? { kind: 'neg', arg } : arg;
        }
        if (t.type === 'lp') {
            const inner = expr(0);
            if (toks[cur++].type !== 'rp')
                throw new CompileError(`Expected ')'`, t.pos);
            return inner;
        }
        if (t.type === 'id') {
            const name = t.text.toLowerCase();
            if (toks[cur].type === 'lp') {
                cur++;
                if (!(name in FUNC_ARITY))
                    throw new CompileError(`Unknown function '${t.text}'`, t.pos);
                const fn = name;
                const args = [];
                if (toks[cur].type !== 'rp') {
                    args.push(expr(0));
                    while (toks[cur].type === 'comma') {
                        cur++;
                        args.push(expr(0));
                    }
                }
                if (toks[cur++].type !== 'rp')
                    throw new CompileError(`Expected ')' after ${fn}`, t.pos);
                if (args.length !== FUNC_ARITY[fn])
                    throw new CompileError(`'${fn}' expects ${FUNC_ARITY[fn]} arg(s)`, t.pos);
                return { kind: 'call', fn, args };
            }
            if (name in CONSTANTS)
                return { kind: 'num', value: Math.fround(CONSTANTS[name]) };
            if (name === 'x' || name === 'y' || name === 't')
                return { kind: 'var', name };
            throw new CompileError(`Unknown identifier '${t.text}'`, t.pos);
        }
        throw new CompileError(`Unexpected token '${t.text || 'EOF'}'`, t.pos);
    };
    const expr = (minBP) => {
        let lhs = primary();
        while (toks[cur].type === 'op') {
            const op = toks[cur].text;
            const lbp = op === '+' || op === '-' ? 10 : 20;
            if (lbp < minBP)
                break;
            cur++;
            lhs = { kind: 'bin', op, left: lhs, right: expr(lbp + 1) };
        }
        return lhs;
    };
    const root = expr(0);
    if (toks[cur].type !== 'eof')
        throw new CompileError(`Trailing token '${toks[cur].text}'`, toks[cur].pos);
    return root;
}
export function divSafe(a, b) {
    return Math.fround(a / (b < 0 ? Math.min(b, -1e-6) : Math.max(b, 1e-6)));
}
export function evalExprJS(node, x, y, t) {
    switch (node.kind) {
        case 'num': return Math.fround(node.value);
        case 'var': return Math.fround(node.name === 'x' ? x : node.name === 'y' ? y : t);
        case 'neg': return Math.fround(-evalExprJS(node.arg, x, y, t));
        case 'bin': {
            const l = evalExprJS(node.left, x, y, t), r = evalExprJS(node.right, x, y, t);
            return node.op === '+' ? Math.fround(l + r) : node.op === '-' ? Math.fround(l - r) : node.op === '*' ? Math.fround(l * r) : divSafe(l, r);
        }
        case 'call': {
            const a = evalExprJS(node.args[0], x, y, t);
            const clampT = a < -TRIG_LIMIT ? -TRIG_LIMIT : a > TRIG_LIMIT ? TRIG_LIMIT : a;
            if (node.fn === 'sin')
                return Math.fround(Math.sin(clampT));
            if (node.fn === 'cos')
                return Math.fround(Math.cos(clampT));
            if (node.fn === 'abs')
                return Math.fround(Math.abs(a));
            if (node.fn === 'sqrt')
                return Math.fround(Math.sqrt(a > 0 ? a : 0));
            if (node.fn === 'tanh')
                return Math.fround(Math.tanh(a));
            const b = evalExprJS(node.args[1], x, y, t);
            return node.fn === 'min' ? (a < b ? a : b) : node.fn === 'max' ? (a > b ? a : b) : Math.fround(Math.sqrt(a * a + b * b));
        }
    }
}
/** Textbook Map-based OOP AST Interpreter (Tier-1 baseline for >100x compiler benchmark). */
export function evalExprTreeWalkBaseline(node, env) {
    const rec = (n) => {
        if (n.kind === 'num')
            return n.value;
        if (n.kind === 'var')
            return env.get(n.name) ?? 0;
        if (n.kind === 'neg')
            return -rec(n.arg);
        if (n.kind === 'bin') {
            const [l, r] = [rec(n.left), rec(n.right)];
            return n.op === '+' ? l + r : n.op === '-' ? l - r : n.op === '*' ? l * r : divSafe(l, r);
        }
        const vals = n.args.map(rec);
        const a = vals[0];
        return n.fn === 'sin' ? Math.sin(a) : n.fn === 'cos' ? Math.cos(a) : n.fn === 'abs' ? Math.abs(a)
            : n.fn === 'sqrt' ? Math.sqrt(Math.max(0, a)) : n.fn === 'tanh' ? Math.tanh(a)
                : n.fn === 'min' ? Math.min(a, vals[1]) : n.fn === 'max' ? Math.max(a, vals[1]) : Math.hypot(a, vals[1]);
    };
    return rec(node);
}
export function optimizeExpr(node) {
    if (node.kind === 'num' || node.kind === 'var')
        return node;
    if (node.kind === 'neg') {
        const arg = optimizeExpr(node.arg);
        return arg.kind === 'num' ? { kind: 'num', value: Math.fround(-arg.value) } : arg.kind === 'neg' ? arg.arg : { kind: 'neg', arg };
    }
    if (node.kind === 'bin') {
        const left = optimizeExpr(node.left), right = optimizeExpr(node.right);
        if (left.kind === 'num' && right.kind === 'num')
            return { kind: 'num', value: evalExprJS({ kind: 'bin', op: node.op, left, right }, 0, 0, 0) };
        if (node.op === '+' && right.kind === 'num' && right.value === 0)
            return left;
        if (node.op === '+' && left.kind === 'num' && left.value === 0)
            return right;
        if (node.op === '-' && right.kind === 'num' && right.value === 0)
            return left;
        if (node.op === '*' && ((right.kind === 'num' && right.value === 0) || (left.kind === 'num' && left.value === 0)))
            return { kind: 'num', value: 0 };
        if (node.op === '*' && right.kind === 'num' && right.value === 1)
            return left;
        if (node.op === '*' && left.kind === 'num' && left.value === 1)
            return right;
        if (node.op === '/' && right.kind === 'num' && right.value === 1)
            return left;
        return { kind: 'bin', op: node.op, left, right };
    }
    const args = node.args.map(optimizeExpr);
    return args.every((a) => a.kind === 'num') ? { kind: 'num', value: evalExprJS({ kind: 'call', fn: node.fn, args }, 0, 0, 0) } : { kind: 'call', fn: node.fn, args };
}
export function formatExpr(node) {
    if (node.kind === 'num') {
        const s = Number(node.value.toPrecision(7)).toString();
        return node.value < 0 ? `(${s})` : s;
    }
    if (node.kind === 'var')
        return node.name;
    if (node.kind === 'neg')
        return `(-${formatExpr(node.arg)})`;
    if (node.kind === 'bin')
        return `(${formatExpr(node.left)} ${node.op} ${formatExpr(node.right)})`;
    return `${node.fn}(${node.args.map(formatExpr).join(', ')})`;
}
// ============================================================================
// Unified Polymorphic Raw WASM 1.0 + v128 Fixed-Width SIMD Bytecode Emitter
// ============================================================================
const uleb = (val) => {
    const out = [];
    let v = val >>> 0;
    do {
        let b = v & 0x7f;
        v >>>= 7;
        if (v)
            b |= 0x80;
        out.push(b);
    } while (v);
    return out;
};
const f32Bytes = (v, lanes = 1) => {
    const buf = new ArrayBuffer(4 * lanes), dv = new DataView(buf);
    for (let i = 0; i < lanes; i++)
        dv.setFloat32(i * 4, v, true);
    return Array.from(new Uint8Array(buf));
};
const section = (id, p) => [id, ...uleb(p.length), ...p];
const encStr = (s) => { const b = Array.from(new TextEncoder().encode(s)); return [...uleb(b.length), ...b]; };
class CodeBuffer {
    ops = [];
    emit(bytes, mnemonic, delta) { this.ops.push({ bytes, mnemonic, delta }); }
    toBytes() { const o = []; for (const op of this.ops)
        o.push(...op.bytes); return o; }
    verifyStack() {
        let depth = 0, maxDepth = 0, ok = true;
        for (const op of this.ops) {
            depth += op.delta;
            if (depth < 0)
                ok = false;
            if (depth > maxDepth)
                maxDepth = depth;
        }
        return { valid: ok && depth === 1, maxDepth, finalDepth: depth };
    }
    disassemble(limit = 48) {
        return this.ops.slice(0, limit).map((op) => `${op.bytes.slice(0, 6).map((b) => b.toString(16).padStart(2, '0')).join(' ').padEnd(18, ' ')} ${op.mnemonic}`);
    }
}
function makeIsa(vars, tmpA, tmpB, simd, codes) {
    const op = ([code, name, delta]) => (b) => b.emit(simd ? [0xfd, ...uleb(code)] : [code], name, delta);
    return {
        vars, tmpA, tmpB,
        const: (b, v) => simd
            ? b.emit([0xfd, 12, ...f32Bytes(v, 4)], `v128.const [${v.toPrecision(4)} x4]`, 1)
            : b.emit([0x43, ...f32Bytes(v, 1)], `f32.const ${v.toPrecision(4)}`, 1),
        add: op(codes.add), sub: op(codes.sub), mul: op(codes.mul), div: op(codes.div),
        abs: op(codes.abs), neg: op(codes.neg), sqrt: op(codes.sqrt), nearest: op(codes.nearest),
        min: op(codes.min), max: op(codes.max), lt: op(codes.lt), select: op(codes.select),
    };
}
const SCALAR_ISA = makeIsa({ x: 0, y: 1, t: 2 }, 3, 4, false, {
    add: [0x92, 'f32.add', -1], sub: [0x93, 'f32.sub', -1], mul: [0x94, 'f32.mul', -1], div: [0x95, 'f32.div', -1],
    abs: [0x8b, 'f32.abs', 0], neg: [0x8c, 'f32.neg', 0], sqrt: [0x91, 'f32.sqrt', 0], nearest: [0x90, 'f32.nearest', 0],
    min: [0x96, 'f32.min', -1], max: [0x97, 'f32.max', -1], lt: [0x5d, 'f32.lt', -1], select: [0x1b, 'select', -2],
});
const SIMD_ISA = makeIsa({ x: 6, y: 7, t: 8 }, 9, 10, true, {
    add: [228, 'f32x4.add', -1], sub: [229, 'f32x4.sub', -1], mul: [230, 'f32x4.mul', -1], div: [231, 'f32x4.div', -1],
    abs: [224, 'f32x4.abs', 0], neg: [225, 'f32x4.neg', 0], sqrt: [227, 'f32x4.sqrt', 0], nearest: [106, 'f32x4.nearest', 0],
    min: [234, 'f32x4.pmin', -1], max: [235, 'f32x4.pmax', -1], lt: [67, 'f32x4.lt', -1], select: [82, 'v128.bitselect', -2],
});
function emitHorner(b, isa, xLoc, coeffs) {
    for (let i = 0; i < coeffs.length - 1; i++) {
        isa.const(b, coeffs[i]);
        b.emit([0x20, xLoc], `local.get $${xLoc}`, 1);
    }
    isa.const(b, coeffs[coeffs.length - 1]);
    for (let i = 0; i < coeffs.length - 1; i++) {
        isa.mul(b);
        isa.add(b);
    }
}
function emitClamp(b, isa, emitArg, lo, hi) {
    isa.const(b, lo);
    emitArg();
    isa.max(b);
    isa.const(b, hi);
    isa.min(b);
}
function emitPolyAST(node, b, isa) {
    const get = (l) => b.emit([0x20, l], `local.get $${l}`, 1);
    const set = (l) => b.emit([0x21, l], `local.set $${l}`, -1);
    const tee = (l) => b.emit([0x22, l], `local.tee $${l}`, 0);
    if (node.kind === 'num') {
        isa.const(b, node.value);
        return;
    }
    if (node.kind === 'var') {
        get(isa.vars[node.name]);
        return;
    }
    if (node.kind === 'neg') {
        emitPolyAST(node.arg, b, isa);
        isa.neg(b);
        return;
    }
    if (node.kind === 'bin') {
        emitPolyAST(node.left, b, isa);
        emitPolyAST(node.right, b, isa);
        if (node.op === '+')
            isa.add(b);
        else if (node.op === '-')
            isa.sub(b);
        else if (node.op === '*')
            isa.mul(b);
        else {
            // Branchless safe division: denom = b < 0 ? min(-1e-6, b) : max(1e-6, b)
            set(isa.tmpA);
            isa.const(b, -1e-6);
            get(isa.tmpA);
            isa.min(b);
            isa.const(b, 1e-6);
            get(isa.tmpA);
            isa.max(b);
            get(isa.tmpA);
            isa.const(b, 0);
            isa.lt(b);
            isa.select(b);
            isa.div(b);
        }
        return;
    }
    const fn = node.fn;
    if (fn === 'abs') {
        emitPolyAST(node.args[0], b, isa);
        isa.abs(b);
    }
    else if (fn === 'sqrt') {
        isa.const(b, 0);
        emitPolyAST(node.args[0], b, isa);
        isa.max(b);
        isa.sqrt(b);
    }
    else if (fn === 'min' || fn === 'max') {
        emitPolyAST(node.args[0], b, isa);
        emitPolyAST(node.args[1], b, isa);
        fn === 'min' ? isa.min(b) : isa.max(b);
    }
    else if (fn === 'hypot') {
        emitPolyAST(node.args[0], b, isa);
        tee(isa.tmpA);
        get(isa.tmpA);
        isa.mul(b);
        emitPolyAST(node.args[1], b, isa);
        tee(isa.tmpA);
        get(isa.tmpA);
        isa.mul(b);
        isa.add(b);
        isa.sqrt(b);
    }
    else if (fn === 'sin' || fn === 'cos') {
        // 4-stage Cody-Waite exact mantissa range reduction on [-262144, 262144]
        emitClamp(b, isa, () => emitPolyAST(node.args[0], b, isa), -TRIG_LIMIT, TRIG_LIMIT);
        tee(isa.tmpA);
        isa.const(b, INV_TAU);
        isa.mul(b);
        isa.nearest(b);
        set(isa.tmpB);
        get(isa.tmpA);
        for (const c of CW) {
            get(isa.tmpB);
            isa.const(b, c);
            isa.mul(b);
            isa.sub(b);
        }
        if (fn === 'cos') {
            isa.abs(b);
            set(isa.tmpA);
            isa.const(b, Math.PI * 0.5);
            get(isa.tmpA);
            isa.sub(b);
        }
        else {
            // Branchless fold r in [-pi, pi] -> u = |r + pi/2| - |r - pi/2| - r
            set(isa.tmpA);
            get(isa.tmpA);
            isa.const(b, Math.PI * 0.5);
            isa.add(b);
            isa.abs(b);
            get(isa.tmpA);
            isa.const(b, Math.PI * 0.5);
            isa.sub(b);
            isa.abs(b);
            isa.sub(b);
            get(isa.tmpA);
            isa.sub(b);
        }
        tee(isa.tmpA);
        get(isa.tmpA);
        isa.mul(b);
        set(isa.tmpB);
        get(isa.tmpA);
        emitHorner(b, isa, isa.tmpB, [1, -1 / 6, 1 / 120, -1 / 5040]);
        isa.mul(b);
    }
    else if (fn === 'tanh') {
        emitClamp(b, isa, () => emitPolyAST(node.args[0], b, isa), -4.97, 4.97);
        tee(isa.tmpA);
        get(isa.tmpA);
        isa.mul(b);
        set(isa.tmpB);
        get(isa.tmpA);
        emitHorner(b, isa, isa.tmpB, [135135, 17325, 378, 1]);
        isa.mul(b);
        emitHorner(b, isa, isa.tmpB, [135135, 62370, 3150, 28]);
        isa.div(b);
    }
}
export function compileExprWasm(source, memoryPages = 16) {
    const ast = optimizeExpr(parseExpr(source));
    const scalarBuf = new CodeBuffer(), simdBuf = new CodeBuffer();
    emitPolyAST(ast, scalarBuf, SCALAR_ISA);
    emitPolyAST(ast, simdBuf, SIMD_ISA);
    const stackInfo = simdBuf.verifyStack();
    const fn0Inner = [1, 2, 0x7d, ...scalarBuf.toBytes(), 0x0b];
    // Function 1: evalGrid2DSIMD(outPtr:0, xPtr:1, yPtr:2, t:3(f32), rowBytes:4, height:5)
    // Locals: 6..10 = vX,vY,vT,vTmpA,vTmpB (5 x v128), 11..13 = rowIdx,xOff,rowOutBase (3 x i32)
    const fn1Head = [
        0x20, 3, 0xfd, 19, 0x21, 8, 0x41, 0, 0x21, 11, 0x02, 0x40, 0x03, 0x40, 0x20, 11, 0x20, 5, 0x4f, 0x0d, 1,
        0x20, 2, 0x20, 11, 0x41, 2, 0x74, 0x6a, 0xfd, 9, 2, 0, 0x21, 7, // v128.load32_splat(yPtr + row*4)
        0x20, 0, 0x20, 11, 0x20, 4, 0x6c, 0x6a, 0x21, 13, 0x41, 0, 0x21, 12,
        0x02, 0x40, 0x03, 0x40, 0x20, 12, 0x20, 4, 0x4f, 0x0d, 1,
        0x20, 13, 0x20, 12, 0x6a, 0x20, 1, 0x20, 12, 0x6a, 0xfd, 0, 2, 0, 0x21, 6, // v128.load(xPtr + xOff)
    ];
    const fn1Tail = [
        0xfd, 11, 2, 0, 0x20, 12, 0x41, 16, 0x6a, 0x21, 12, 0x0c, 0, 0x0b, 0x0b,
        0x20, 11, 0x41, 1, 0x6a, 0x21, 11, 0x0c, 0, 0x0b, 0x0b, 0x0b,
    ];
    const fn1Inner = [2, 5, 0x7b, 3, 0x7f, ...fn1Head, ...simdBuf.toBytes(), ...fn1Tail];
    const bytes = new Uint8Array([
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        ...section(1, [2, 0x60, 3, 0x7d, 0x7d, 0x7d, 1, 0x7d, 0x60, 6, 0x7f, 0x7f, 0x7f, 0x7d, 0x7f, 0x7f, 0]),
        ...section(3, [2, 0, 1]),
        ...section(5, [1, 0x00, ...uleb(memoryPages)]),
        ...section(7, [3, ...encStr('memory'), 2, 0, ...encStr('evalPoint'), 0, 0, ...encStr('evalGrid2DSIMD'), 0, 1]),
        ...section(10, [2, ...uleb(fn0Inner.length), ...fn0Inner, ...uleb(fn1Inner.length), ...fn1Inner]),
    ]);
    const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes));
    const exp = inst.exports;
    let cachedW = -1, cachedH = -1;
    return {
        source, ast, bytes, disassembly: simdBuf.disassemble(), stackInfo, memory: exp.memory, evalPoint: exp.evalPoint,
        evalGridSIMD(out, width, height, t) {
            const padW = (width + 3) & ~3;
            const xBytes = padW * 4, yBytes = height * 4, rowBytes = padW * 4;
            const outBase = xBytes + yBytes, total = outBase + rowBytes * height;
            if (total > exp.memory.buffer.byteLength) {
                exp.memory.grow(Math.ceil((total - exp.memory.buffer.byteLength) / 65536));
                cachedW = -1;
            }
            if (cachedW !== width || cachedH !== height) {
                const xv = new Float32Array(exp.memory.buffer, 0, padW);
                const yv = new Float32Array(exp.memory.buffer, xBytes, height);
                for (let i = 0; i < padW; i++)
                    xv[i] = ((Math.min(i, width - 1) + 0.5) / width) * 2 - 1;
                for (let j = 0; j < height; j++)
                    yv[j] = ((j + 0.5) / height) * 2 - 1;
                cachedW = width;
                cachedH = height;
            }
            // Single zero-overhead 2D WASM SIMD invocation across all W * H cells!
            exp.evalGrid2DSIMD(outBase, 0, xBytes, t, rowBytes, height);
            if (padW === width) {
                out.set(new Float32Array(exp.memory.buffer, outBase, width * height));
            }
            else {
                for (let j = 0; j < height; j++) {
                    out.set(new Float32Array(exp.memory.buffer, outBase + j * rowBytes, width), j * width);
                }
            }
        },
    };
}
const VAR_ARB = arbOneOf(['x', 'y', 't']);
const BIN_ARB = arbOneOf(['+', '-', '*', '/']);
const FN1_ARB = arbOneOf(['sin', 'cos', 'abs', 'sqrt', 'tanh']);
const FN2_ARB = arbOneOf(['min', 'max', 'hypot']);
export function arbExprAST(maxDepth = 3) {
    const numArb = arbFloat(-4, 4);
    const gen = (rng, d) => {
        if (d <= 0 || rng() < 0.28) {
            return rng() < 0.65 ? { kind: 'var', name: VAR_ARB.generate(rng, 1) } : { kind: 'num', value: Math.fround(Number(numArb.generate(rng, 1).toFixed(3))) };
        }
        const p = rng();
        if (p < 0.14)
            return { kind: 'neg', arg: gen(rng, d - 1) };
        if (p < 0.62)
            return { kind: 'bin', op: BIN_ARB.generate(rng, 1), left: gen(rng, d - 1), right: gen(rng, d - 1) };
        if (p < 0.88)
            return { kind: 'call', fn: FN1_ARB.generate(rng, 1), args: [gen(rng, d - 1)] };
        return { kind: 'call', fn: FN2_ARB.generate(rng, 1), args: [gen(rng, d - 1), gen(rng, d - 1)] };
    };
    function* shrink(n) {
        if (n.kind === 'num') {
            for (const v of numArb.shrink(n.value))
                yield { kind: 'num', value: Math.fround(v) };
            return;
        }
        if (n.kind === 'var')
            return;
        yield { kind: 'num', value: 0 };
        yield { kind: 'var', name: 'x' };
        if (n.kind === 'neg') {
            yield n.arg;
            for (const s of shrink(n.arg))
                yield { kind: 'neg', arg: s };
        }
        else if (n.kind === 'bin') {
            yield n.left;
            yield n.right;
            for (const l of shrink(n.left))
                yield { kind: 'bin', op: n.op, left: l, right: n.right };
            for (const r of shrink(n.right))
                yield { kind: 'bin', op: n.op, left: n.left, right: r };
        }
        else {
            for (const a of n.args)
                yield a;
            for (let i = 0; i < n.args.length; i++) {
                for (const s of shrink(n.args[i])) {
                    const args = n.args.slice();
                    args[i] = s;
                    yield { kind: 'call', fn: n.fn, args };
                }
            }
        }
    }
    return { generate: (rng) => gen(rng, maxDepth), shrink };
}
