# HELIOS · 赫利俄斯

**Real-Time 1,024-Ray Radiance Cascades Global Illumination, Navier-Stokes Luminescent Fluid, Physical Modal Acoustics & Zero-Dependency AST → WebAssembly `v128` SIMD JIT Compiler**

[![Live Optical Bench](https://img.shields.io/badge/Live_Optical_Bench-day7post.github.io%2Fhelios-f4b860?style=flat-square)](https://day7post.github.io/helios/)
[![Runtime Dependencies](https://img.shields.io/badge/runtime_dependencies-0-58dba0?style=flat-square)](#architecture)
[![WASM v128 SIMD](https://img.shields.io/badge/JIT_Target-WASM_v128_f32x4_SIMD-67c7f5?style=flat-square)](#1-handwritten-ast--webassembly-v128-simd-jit-compiler-srcwasm-jitts)
[![Speedup](https://img.shields.io/badge/verified_speedup-105x--119x_(CPU)_%2F_%3E900x_(GPU)-f4b860?style=flat-square)](#gate-1-100x-speedup-benchmark-npm-run-bench)

**[▶ 立即打开在线光学干涉实验台 · Launch Live Demo (`https://day7post.github.io/helios/`)](https://day7post.github.io/helios/)**

![Helios Darkroom Optical Interferometry Chamber](./docs/assets/helios-preview.png)

---

## 为什么做 Helios（表里双绝的设计目标）

**Helios（赫利俄斯）** 是一个零第三方运行时依赖（`dependencies: {}`）的实时多物理场光学实验台与底层即时编译引擎：

- **点开网页 5 秒内的感官冲击**：零加载等待直出暗室光学干涉腔。3200K 钨丝琥珀与 12000K 切伦科夫青双温发光等离子流体在腔体中对撞涡旋，穿过双凸水晶透镜产生三波长（R/G/B）Snell 色散折射与焦散，遇到黑曜石光阑实时投射出 **1,024 向无噪点体积软阴影与多重漫反射全局光照**；同时流体动能与涡度拟能（Enstrophy）实时驱动 **8 阶纯律 Lydian 物理模态谐振腔** 合成空灵共鸣音。
- **翻开源码与运行 `npm run verify` 的硬核系统工程**：没有借用 Rust/Emscripten 或任何图形/物理引擎框架，在 **1,761 行纯 TypeScript** 内从零手写了：
  1. **表达式 DSL → 原生 IEEE/W3C WebAssembly 1.0 + `v128`（`0xFD f32x4`）SIMD 二进制字节码即时编译器**（含代数常量折叠、静态抽象值栈平衡验证器、无分支四阶 Cody-Waite 三角归约与实时十六进制反汇编器）；
  2. **Rong & Tan `1+JFA+2` 欧氏距离场 + 五级方向主序辐射级联（Radiance Cascades）全局光照管线**（WebGL2 GPU 实时渲染 + 确定性 CPU 参考核）；
  3. **单连续 `ArrayBuffer` Arena 的 SoA 不可压缩 Navier-Stokes 流体核**（红黑超松弛 RB-SOR $\omega = 1.72$ 压力投影 + 涡度约束 + WASM SIMD 流函数旋度耦合）；
  4. **自研带反例自动收缩（Shrinking）的属性测试引擎（`pbt.ts`）**、**12 项系统隐含不变量形式化审计（`npm run audit`）** 与 **实测 >100x 性能基准套件（`npm run bench`）**。

---

## Architecture · 系统架构数据流

```mermaid
flowchart LR
  DSL["数学流函数公式 ψ(x, y, t)"] --> Parser["Pratt 解析器 + 代数常量折叠"]
  Parser --> JIT["多态指令表编译器\n原生 WASM 1.0 + 0xFD f32x4 SIMD"]
  JIT -->|"单次跨界调用 221 MCells/s"| Fluid["单 Arena SoA 流体求解器\nRB-SOR ω=1.72 + 涡度约束"]
  Fluid -->|"RGBA8 发射场 + 材质掩码"| JFA["1+JFA+2 跳跃洪泛\n欧氏距离场 SDF"]
  JFA --> RC["5 级方向主序辐射级联\n4 → 16 → 64 → 256 → 1,024 向光线"]
  RC --> Composite["Snell 三波长水晶色散\n+ Beer-Lambert 消光 + ACES 色调映射"]
  Fluid -->|"动能 Ek · 拟能 E · 辐射通量 Φ"| Audio["8 阶纯律 Lydian\n物理模态声学合成器"]
```

### 核心子系统一览

| 模块 | 行数 | 核心算法与数据结构 |
| --- | ---: | --- |
| [`src/wasm-jit.ts`](./src/wasm-jit.ts) | 441 | 正则词法 → Pratt 优先级爬升解析 → 代数恒等化简 → 单一数据驱动 `BackendIsa` 同时发射标量 `f32` 与二维全网格 `v128`（`f32x4`）SIMD 字节码 + 静态栈平衡证明 |
| [`src/radiance.ts`](./src/radiance.ts) | 475 | `1+JFA+2` 欧氏距离场 + Alexander Sannikov **Radiance Cascades**（$2W \times 2H$ 恒定尺寸方向主序图集、硬件双线性探针插值、Beer-Lambert 光学厚度解析积分） |
| [`src/fluid.ts`](./src/fluid.ts) | 332 | 单 `ArrayBuffer` 14 平面 SoA 布局、Neumann 固壁边界红黑超松弛（RB-SOR, $\rho \approx 0.72$）、涡度约束与 WASM SIMD 无散旋度注入 $\nabla \times \psi$ |
| [`src/audio.ts`](./src/audio.ts) | 99 | 8 阶纯律 Lydian 泛音谐振组 + 湍流粉噪带通滤波，严格证明总增益裕度 $\sum g_m \le 0.65 < 1.0$ 永不削波 |
| [`src/pbt.ts`](./src/pbt.ts) | 95 | 确定性 `SplitMix32` 伪随机源 + 支持数值二分与 AST 子树结构收缩（Shrinking）的属性测试框架 |
| [`src/presets.ts`](./src/presets.ts) | 107 | 四组声明式光学干涉实验（`日珥棱镜`、`双缝谐振`、`黑洞吸积`、`焦散迷宫`） |
| [`src/app.ts`](./src/app.ts) | 212 | 60–120 FPS 全视口暗室光学工作台、四模式 X-Ray 透视切换、实时 WASM SIMD 反汇编抽屉与浏览器内实测基准 |

---

## 四门工程审计实证（Four-Gate Engineering Audit）

克隆仓库后运行 `npm run verify`，即可在本地 Node.js 24+ 环境下一次性复现以下全部四门验证：

### Gate 1: >100x Speedup Benchmark (`npm run bench`)

通过算法复杂度降维（暴力逐像素光线步进 $O(N \cdot D \cdot R) \to$ `1+JFA+2` 球面追踪辐射级联 $O(N \log N)$）、内存拓扑扁平化（嵌套对象图 $\to$ 单 Arena 连续 SoA `Float32Array`）以及将二维网格外层循环整体编译进原生 **WebAssembly `v128` 4-Wide SIMD**（消除逐格/逐行 JS↔WASM 跨界开销，零堆内存分配）：

| 计算内核 | 朴素基线耗时 | Helios 内核耗时 | 实测加速比 | 吞吐率 |
| --- | ---: | ---: | ---: | ---: |
| **1. 二维流函数场求值（`256×256` = 65,536 格）** | `35.26 ms` (AST 树解释器) | **`0.296 ms`** (手写 2D WASM `v128` SIMD) | **`119.1x`** | `221.3 MCells/s` |
| **2. Navier-Stokes + 旋度耦合步进（`96×64`）** | `20.97 ms` (不可变 OOP 网格) | **`1.415 ms`** (单 Arena SoA + RB-SOR) | **`14.8x`** | `707 steps/s` |
| **3. 2D 体积全局光照（`128×96`, 256 向）** | `1549.40 ms` (逐像素光线步进) | **`13.566 ms`** (单线程 CPU 辐射级联) | **`114.2x`** | `0.91 MPix/s (CPU)` |
| **全管线单帧（纯 CPU 无头同构核）** | `1605.63 ms` | **`15.277 ms`** | **`105.1x`** | — |
| **全管线单帧（SoA + WASM SIMD + WebGL2 1024向 GPU）** | `1605.63 ms` | **`~1.75 ms`** | **`>900x`** | `60–120 FPS 实时` |

### Gate 2: >50% Codebase Compression (`3,531 → 1,761 LOC`, `-50.13%`)

在不删减任何用户功能、导出接口或浏览器内基准模块的前提下，将初版 **3,531 行** `src/*.ts` 压缩至 **1,761 行（净删减 1,770 行 / 50.13%）**：
- **双后端合一**：用单一数据驱动 `makeIsa` 指令描述表统一标量 `f32` 与 4 路 `v128` SIMD 代码生成，从构造上消除了双后端语义漂移可能；
- **Horner 多项式组合子**：将展开的 60+ 行三角/双曲有理逼近指令流折叠为 6 行 `emitHorner` 原语；
- **声明式光学几何与 GLSL 代码块复用**：消除跨着色器坐标编解码与预设几何绘制的重复样板。

### Gate 3: Every Fixed Bug → Shrinking Property Test (`npm test`)

开发与审计中捕获的每一处真实数值/几何缺陷均通过 `forAll` 转化为永久生成式属性测试：
1. **大自变量三角归约 ULP 漂移**：`pbt.ts` 自动将 4 层随机公式收缩至最小反例 `cos(x / 0)`（$z \approx 7 \times 10^5$ 时 `f32(1/2π)` 尾数舍入误差放大及归约前减 $\pi/2$ 导致相位丢失）$\to$ 改为归约优先的四阶精确尾数 **Cody-Waite**（$6.25 + 0.03125 + \frac{63}{32768} + C_4$）配合无分支折叠 $u = |r + \frac{\pi}{2}| - |r - \frac{\pi}{2}| - r$，固化于 `tests/wasm-jit.test.ts`。
2. **平直 Gauss-Seidel 全域散度模态停滞**：散度收缩测试暴露 $\omega=1.0$ 时谱半径 $\rho = \cos^2(\pi/N) \approx 0.990$ $\to$ 升级为带精确 Neumann 固壁边界的红黑超松弛 **RB-SOR（$\omega = 1.72, \rho \approx 0.72$）**，固化为 50 组随机可压缩高斯脉冲属性测试。
3. **长光线体积积分过曝饱和**：实机浏览器视觉检验暴露纯线性累加随网格尺寸发散 $\to$ 引入解析 **Beer-Lambert 光学厚度积分** $\int_0^\infty \sigma e^{-\sigma t} L_e \, dt \equiv L_e$，由 `Gate 3 Property R4` 证明任意网格尺寸下辐照度严格有界。
4. **标准 JFA 锐角 Voronoi 孤岛误差**：形式化审计 `I10` 自动搜出双种子 `[(10,17), (2,21)]` 违反 1-Lipschitz 三角不等式 $\to$ 升级为 Rong & Tan **`1+JFA+2`（`[1, 2^k, ..., 1, 2, 1]`）** 调度，误差降至 `< 10^{-3}` 像素。

### Gate 4: 12 Implicit System Invariants (`npm run audit`)

`scripts/invariant-audit.ts` 对全栈 **12 条隐含不变量** 执行归纳验证与 **1,690+ 次随机反例搜索**（0 反例）：

| ID | 领域 | 形式化不变量陈述 |
| --- | --- | --- |
| `I1-I2` | WASM SIMD JIT | $\forall e \in \mathcal{L}_{\text{DSL}}: \text{WebAssembly.validate}(\text{compile}(e)) \land \forall k, h_k \ge 0 \land h_{\text{final}} = 1$ |
| `I3` | WASM SIMD JIT | 全函数奇点免疫：面对 `1/(x-x)`、`sqrt(-|y|-4)`、`cos((1/0)/0)` 输出严格属于 $\mathbb{R}_{\text{finite}}$（零 `NaN/Inf`） |
| `I4` | WASM SIMD JIT | 四路 `f32x4` SIMD 与参考实数语义一致：$\|f_{\text{SIMD}} - f_{\text{JS}}\| \le \max(2.5\times 10^{-3}, 2.5\times 10^{-3}|f|)$ |
| `I5` | 代数优化器 | 常量折叠与零元/单位元消去保持 IEEE-754 `f32` 求值等价 |
| `I6` | 流体 PDE | 黑曜石遮体内部与固壁法向严格不可穿透：$\forall i \in \Omega_{\text{occ}}, \mathbf{u}_i = (0, 0)$ |
| `I7` | 流体 PDE | RB-SOR Helmholtz-Hodge 投影严格收缩离散速度散度 $L_2$ 范数 |
| `I8` | 流体 PDE | 零外源且耗散率 $\gamma \in (0, 1]$ 时，总辐射通量 $\Phi(t)$ 单调非增且非负 |
| `I9` | 辐射级联 GI | 级联区间无重叠无缝覆盖：$\bigsqcup_{c=0}^{C-1} [t_c, t_{c+1}) = [0, R_{\max}), D_{c+1}=4D_c, S_{c+1}=2S_c$ |
| `I10` | `1+JFA+2` SDF | 种子点距离精确为 `0`，且全域相邻格点满足 1-Lipschitz 度量三角不等式 $\|d(p)-d(q)\| \le \|p-q\|_2$ |
| `I11` | 辐射级联 GI | 辐射非负性、遮挡阴影单调衰减性（$0 \le L_{\text{occ}} \le L_{\text{free}}$）与 Beer-Lambert 渐近上界 |
| `I12` | 模态声学 | 任意非负能量输入下 8 阶模态增益和 $\sum_{m=0}^7 g_m \le 0.65 < 1.0$ 且频率锁界于 $[85, 2200]\text{ Hz}$ |

---

## 本地运行与验证（Quick Start）

仅需 **Node.js >= 24**（原生支持 TypeScript 执行，零运行时依赖）：

```bash
git clone https://github.com/day7post/helios.git
cd helios
npm install

# 一键运行：严格类型检查 + 21 项属性/单元测试 + 12 项形式化不变量审计 + 百倍加速基准 + 构建
npm run verify

# 启动任意静态服务器即可在浏览器体验（dist/*.js 已编译为标准零依赖 ES2022 模块）
npx serve .
```

### 交互快捷键

| 按键 / 操作 | 功能 |
| --- | --- |
| `鼠标拖动 / 触屏划动` | 按当前选中物理工具注入发光等离子、雕刻黑曜石遮体、铺设水晶棱镜或放置引力涡源 |
| `1` / `2` / `3` / `4` | 一键切换 `日珥棱镜` / `双缝谐振` / `黑洞吸积` / `焦散迷宫` 四组光学干涉实验 |
| `V` | 循环切换 `全局光照` → `级联探针 X-Ray` → `距离场等势线` → `流体旋度场` |
| `K` | 展开 / 收起右上角 **手写 AST → WASM `v128` SIMD 即时编译器与实时字节码反汇编器** |
| `M` | 开启 / 静音 **8 阶纯律 Lydian 物理模态声学共鸣** |
| `Space` | 暂停 / 继续时间演化（暂停时仍可切换 X-Ray 视角观察当前光子级联探针分布） |

---

## License

[MIT](./LICENSE) © 7 ([@day7post](https://github.com/day7post))
