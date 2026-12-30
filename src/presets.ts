/**
 * Data-Driven Optical Interferometry & Magnetohydrodynamic Presets.
 */

import { FluidGrid, MAT_OCCLUDER, MAT_PRISM, MAT_VACUUM, type VortexWell } from './fluid.ts';

export interface OpticalPreset {
  readonly id: string;
  readonly name: string;
  readonly subtitle: string;
  readonly formula: string;
  readonly fieldStrength: number;
  readonly circles?: readonly [x: number, y: number, r: number, mat: number][];
  readonly segments?: readonly [x0: number, y0: number, x1: number, y1: number, r: number, mat: number][];
  readonly vortices?: readonly VortexWell[];
  emitContinuous(grid: FluidGrid, t: number): void;
}

const ringSegments = (): [number, number, number, number, number, number][] =>
  Array.from({ length: 28 }, (_, i) => i)
    .filter((i) => i % 7 > 1)
    .map((i) => {
      const a0 = (i / 28) * Math.PI * 2, a1 = ((i + 1) / 28) * Math.PI * 2;
      return [0.5 + Math.cos(a0) * 0.24, 0.5 + Math.sin(a0) * 0.32, 0.5 + Math.cos(a1) * 0.24, 0.5 + Math.sin(a1) * 0.32, 0.018, MAT_OCCLUDER];
    });

export const OPTICAL_PRESETS: readonly OpticalPreset[] = [
  {
    id: 'solar-prism',
    name: '日珥棱镜',
    subtitle: '双温等离子对撞穿过双凸水晶透镜与黑曜石光阑',
    formula: 'sin(x * pi * 2 + t * 1.1) * cos(y * pi * 2 - t * 0.8) * 0.65',
    fieldStrength: 4.5,
    circles: [[0.5, 0.5, 0.115, MAT_PRISM], [0.5, 0.39, 0.065, MAT_PRISM], [0.5, 0.61, 0.065, MAT_PRISM]],
    segments: [
      [0.34, 0.2, 0.34, 0.33, 0.022, MAT_OCCLUDER], [0.34, 0.67, 0.34, 0.8, 0.022, MAT_OCCLUDER],
      [0.66, 0.2, 0.66, 0.33, 0.022, MAT_OCCLUDER], [0.66, 0.67, 0.66, 0.8, 0.022, MAT_OCCLUDER],
    ],
    vortices: [{ x: 0.5, y: 0.5, swirl: 8.5, pull: 1.2 }],
    emitContinuous(g, t) {
      const w = Math.sin(t * 1.7) * 0.09, vy = Math.cos(t * 1.4) * 8;
      g.splatPlasma(0.14, 0.5 + w, 26, vy, 0.032, [1.55, 0.72, 0.16]);
      g.splatPlasma(0.86, 0.5 - w, -26, -vy, 0.032, [0.16, 0.88, 1.65]);
    },
  },
  {
    id: 'double-slit',
    name: '双缝谐振',
    subtitle: '黑曜石杨氏双缝光栅投射多锥软阴影与色散干涉束',
    formula: 'sin(y * tau * 1.5 - t * 1.6) * tanh(x * 3) * 0.55',
    fieldStrength: 3.8,
    circles: [[0.58, 0.37, 0.068, MAT_PRISM], [0.58, 0.63, 0.068, MAT_PRISM], [0.76, 0.5, 0.042, MAT_OCCLUDER]],
    segments: [
      [0.38, 0.04, 0.38, 0.33, 0.022, MAT_OCCLUDER],
      [0.38, 0.43, 0.38, 0.57, 0.022, MAT_OCCLUDER],
      [0.38, 0.67, 0.38, 0.96, 0.022, MAT_OCCLUDER],
    ],
    emitContinuous(g, t) {
      const s = Math.sin(t * 2.1) * 0.03;
      g.splatPlasma(0.16, 0.37 + s, 30, 1.5, 0.034, [1.65, 0.82, 0.2]);
      g.splatPlasma(0.16, 0.63 - s, 30, -1.5, 0.034, [1.45, 0.38, 0.98]);
    },
  },
  {
    id: 'blackhole-accretion',
    name: '黑洞吸积',
    subtitle: '中央事件视界遮体与强旋引力井卷出日食阴影锥',
    formula: 'tanh(1 / (hypot(x, y) + 0.18)) * sin(t * 0.8 + hypot(x, y) * 8)',
    fieldStrength: 5.2,
    circles: [
      [0.5, 0.5, 0.125, MAT_PRISM], [0.5, 0.5, 0.062, MAT_OCCLUDER],
      [0.28, 0.28, 0.032, MAT_OCCLUDER], [0.72, 0.72, 0.032, MAT_OCCLUDER],
    ],
    vortices: [{ x: 0.5, y: 0.5, swirl: 26.0, pull: 7.5 }],
    emitContinuous(g, t) {
      for (const [a, col] of [[t * 0.9, [1.7, 0.72, 0.18]], [t * 0.9 + Math.PI, [0.2, 0.95, 1.75]]] as const) {
        g.splatPlasma(0.5 + Math.cos(a) * 0.27, 0.5 + Math.sin(a) * 0.27, -Math.sin(a) * 24, Math.cos(a) * 24, 0.03, col);
      }
    },
  },
  {
    id: 'caustic-labyrinth',
    name: '焦散迷宫',
    subtitle: '环形破缺黑曜石腔体与四象限棱镜柱的多重漫反射回廊',
    formula: 'sin(x * tau * 1.5 + t) * sin(y * tau * 1.5 - t * 1.2)',
    fieldStrength: 6.4,
    segments: ringSegments(),
    circles: [
      [0.41, 0.41, 0.052, MAT_PRISM], [0.59, 0.41, 0.052, MAT_PRISM],
      [0.41, 0.59, 0.052, MAT_PRISM], [0.59, 0.59, 0.052, MAT_PRISM],
      [0.5, 0.5, 0.025, MAT_VACUUM],
    ],
    emitContinuous(g, t) {
      const vx = Math.cos(t * 2.3) * 26, vy = Math.sin(t * 2.3) * 26;
      g.splatPlasma(0.5, 0.5, vx, vy, 0.03, [0.22, 1.55, 0.88]);
      g.splatPlasma(0.5, 0.5, -vx, -vy, 0.028, [1.65, 0.68, 0.22]);
    },
  },
];

export function applyPreset(grid: FluidGrid, preset: OpticalPreset): void {
  grid.clear(true);
  for (const [x0, y0, x1, y1, r, m] of preset.segments ?? []) grid.paintSegmentMaterial(x0, y0, x1, y1, r, m);
  for (const [x, y, r, m] of preset.circles ?? []) grid.paintMaterial(x, y, r, m);
  grid.vortices = (preset.vortices ?? []).map((v) => ({ ...v }));
  for (let i = 0; i < 6; i++) { preset.emitContinuous(grid, i * 0.12); grid.step(1 / 60, { pressureIterations: 14 }); }
}
