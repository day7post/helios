/**
 * Physical Modal Acoustic Synthesizer (8-mode Just-Intonation Lydian Resonator Bank).
 */

import type { FluidMetrics } from './fluid.ts';

export interface AcousticFrame {
  readonly frequencies: readonly number[];
  readonly gains: readonly number[];
  readonly breathCutoff: number;
  readonly breathGain: number;
  readonly pan: number;
}

const LYDIAN = [1, 9 / 8, 5 / 4, 45 / 32, 3 / 2, 27 / 16, 15 / 8, 2] as const;
const clamp = (v: number, lo: number, hi: number) => (!Number.isFinite(v) ? lo : v < lo ? lo : v > hi ? hi : v);

export function mapFluidToAcoustics(m: FluidMetrics): AcousticFrame {
  const eN = Math.tanh(Math.sqrt(clamp(m.kineticEnergy, 0, 1e6)) * 0.28);
  const sN = Math.tanh(Math.sqrt(clamp(m.enstrophy, 0, 1e6)) * 0.32);
  const fN = Math.tanh(clamp(m.radiantFlux, 0, 1e6) * 0.00045);
  const root = 110 * (1 + (1 - clamp(m.centroidY, 0, 1)) * 0.22 + sN * 0.08);
  const act = 0.03 + 0.97 * Math.max(eN * 0.75, fN * 0.65);

  let rawSum = 0;
  const frequencies: number[] = [], raw: number[] = [];
  for (let i = 0; i < 8; i++) {
    frequencies.push(clamp(root * LYDIAN[i]! * (i >= 4 ? 1 + sN * 0.5 : 1) * (1 + Math.sin(i * 1.7 + sN * 3.1) * 0.0035), 85, 2200));
    const g = act * Math.pow(0.68 + 0.28 * sN, i);
    raw.push(g); rawSum += g;
  }
  const budget = 0.52 * (0.12 + 0.88 * Math.max(eN, fN * 0.7));
  const scale = rawSum > 1e-6 ? Math.min(budget / rawSum, 0.2) : 0;
  return {
    frequencies,
    gains: raw.map((g) => clamp(g * scale, 0, 0.22)),
    breathCutoff: clamp(240 + sN * 2400 + eN * 650, 180, 3600),
    breathGain: clamp(0.005 + sN * 0.085 + eN * 0.04, 0, 0.16),
    pan: clamp((clamp(m.centroidX, 0, 1) - 0.5) * 1.5, -0.85, 0.85),
  };
}

export class ModalAcousticEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private panner: StereoPannerNode | null = null;
  private oscs: OscillatorNode[] = [];
  private gains: GainNode[] = [];
  private filter: BiquadFilterNode | null = null;
  private breath: GainNode | null = null;
  enabled = false;

  toggle(): boolean {
    if (!this.ctx) this.init();
    this.enabled = !this.enabled;
    if (this.ctx && this.master) {
      if (this.enabled && this.ctx.state === 'suspended') void this.ctx.resume();
      this.master.gain.setTargetAtTime(this.enabled ? 0.85 : 0, this.ctx.currentTime, 0.08);
    }
    return this.enabled;
  }

  private init(): void {
    const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!Ctx) return;
    const ctx = (this.ctx = new Ctx()), comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -16; comp.ratio.value = 6; comp.connect(ctx.destination);
    this.master = ctx.createGain(); this.master.gain.value = 0; this.master.connect(comp);
    this.panner = ctx.createStereoPanner(); this.panner.connect(this.master);
    for (let i = 0; i < 8; i++) {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = i % 3 === 0 ? 'triangle' : 'sine'; o.frequency.value = 110 * LYDIAN[i]!; g.gain.value = 0;
      o.connect(g); g.connect(this.panner); o.start();
      this.oscs.push(o); this.gains.push(g);
    }
    const len = ctx.sampleRate * 2, buf = ctx.createBuffer(1, len, ctx.sampleRate), ch = buf.getChannelData(0);
    for (let i = 0, b0 = 0, b1 = 0, b2 = 0; i < len; i++) {
      const w = Math.random() * 2 - 1;
      b0 = 0.99765 * b0 + w * 0.099046; b1 = 0.963 * b1 + w * 0.2965164; b2 = 0.57 * b2 + w * 1.0526913;
      ch[i] = (b0 + b1 + b2 + w * 0.1848) * 0.08;
    }
    const src = ctx.createBufferSource(); src.buffer = buf; src.loop = true;
    this.filter = ctx.createBiquadFilter(); this.filter.type = 'bandpass'; this.filter.Q.value = 2.4;
    this.breath = ctx.createGain(); this.breath.gain.value = 0;
    src.connect(this.filter); this.filter.connect(this.breath); this.breath.connect(this.panner); src.start();
  }

  update(metrics: FluidMetrics): void {
    if (!this.enabled || !this.ctx || !this.panner || !this.filter || !this.breath) return;
    const f = mapFluidToAcoustics(metrics), t = this.ctx.currentTime;
    for (let i = 0; i < 8; i++) {
      this.oscs[i]!.frequency.setTargetAtTime(f.frequencies[i]!, t, 0.06);
      this.gains[i]!.gain.setTargetAtTime(f.gains[i]!, t, 0.07);
    }
    this.filter.frequency.setTargetAtTime(f.breathCutoff, t, 0.06);
    this.breath.gain.setTargetAtTime(f.breathGain, t, 0.07);
    this.panner.pan.setTargetAtTime(f.pan, t, 0.08);
  }
}
