/**
 * 100% local continuous browser microphone listener (adapted from elrobot-agent).
 * Opens the local mic, detects spoken utterances via energy hysteresis + hangover,
 * and posts each audio clip directly to the local Whisper endpoint (/api/voice/utterance).
 */
import type { VoiceUtteranceResponse } from '../types';

const MIME_CANDIDATES = [
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/mp4',
  'audio/ogg;codecs=opus',
];

const VAD_TICK_MS = 25;
const VAD_ON_FACTOR = 3.0;
const VAD_OFF_FACTOR = 1.9;
const VAD_ON_MIN = 0.018;
const VAD_OFF_MIN = 0.011;
const VAD_ATTACK_TICKS = 3;
const VAD_HANGOVER_MS = 750;
const VAD_MIN_VOICED_MS = 220;
const MAX_UTTERANCE_MS = 12000;

export interface VoiceClientState {
  listening: boolean;
  capturing: boolean;
  transcribing: boolean;
  locked: boolean;
  level: number;
  heard: string;
  actionSummary: string;
  inferMs: number | null;
  error: string | null;
}

type Listener = (state: VoiceClientState) => void;

export class LocalVoiceClient {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private samples: Float32Array<ArrayBuffer> | null = null;
  private recorder: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private timer: number | undefined;
  private listeners = new Set<Listener>();

  private vad = {
    floor: 0.006,
    loud: 0,
    active: false,
    startedAt: 0,
    lastVoiceAt: 0,
    voicedMs: 0,
    deafUntil: 0,
  };

  private state: VoiceClientState = {
    listening: false,
    capturing: false,
    transcribing: false,
    locked: false,
    level: 0,
    heard: '',
    actionSummary: '',
    inferMs: null,
    error: null,
  };

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    fn(this.state);
    return () => this.listeners.delete(fn);
  }

  private patch(next: Partial<VoiceClientState>): void {
    this.state = { ...this.state, ...next };
    for (const fn of this.listeners) fn(this.state);
  }

  private readLevel(): number {
    if (!this.analyser || !this.samples) return 0;
    this.analyser.getFloatTimeDomainData(this.samples);
    let sum = 0;
    for (let i = 0; i < this.samples.length; i++) sum += this.samples[i] * this.samples[i];
    return Math.sqrt(sum / this.samples.length);
  }

  private async openMic(): Promise<void> {
    if (this.stream) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Browser mic unavailable. Open Vektor on http://127.0.0.1:8780 or localhost.');
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const ctx = new AudioContext();
    if (ctx.state === 'suspended') await ctx.resume();
    const src = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    analyser.smoothingTimeConstant = 0;
    src.connect(analyser);
    this.stream = stream;
    this.audioCtx = ctx;
    this.analyser = analyser;
    this.samples = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
  }

  private startRecorder(): void {
    if (!this.stream || this.recorder) return;
    const mimeType = MIME_CANDIDATES.find((m) => MediaRecorder.isTypeSupported(m));
    const rec = new MediaRecorder(this.stream, mimeType ? { mimeType } : undefined);
    this.chunks = [];
    rec.ondataavailable = (ev) => {
      if (ev.data.size > 0) this.chunks.push(ev.data);
    };
    rec.start();
    this.recorder = rec;
  }

  private stopRecorder(): Promise<Blob | null> {
    const rec = this.recorder;
    if (!rec) return Promise.resolve(null);
    this.recorder = null;
    return new Promise((resolve) => {
      rec.onstop = () => {
        const blob = new Blob(this.chunks, { type: rec.mimeType || 'audio/webm' });
        this.chunks = [];
        resolve(blob.size > 0 ? blob : null);
      };
      try {
        rec.stop();
      } catch {
        resolve(null);
      }
    });
  }

  private async uploadClip(blob: Blob): Promise<void> {
    this.patch({ transcribing: true, error: null });
    try {
      const form = new FormData();
      form.append('audio', blob, 'utterance.webm');
      const r = await fetch('/api/voice/utterance?speak=true', { method: 'POST', body: form });
      const data = (await r.json()) as VoiceUtteranceResponse;
      if (!r.ok || !data.ok) {
        this.patch({
          transcribing: false,
          error: data.error || 'Local Whisper could not decode audio.',
        });
        return;
      }
      const locked = Boolean((data as { locked?: boolean }).locked);
      if (locked) {
        this.stopListening();
        this.patch({
          transcribing: false,
          locked: true,
          heard: data.text || this.state.heard,
          actionSummary: data.summary || 'Grabbing & throwing. Click Park to listen again.',
          inferMs: data.infer_ms ?? null,
          error: null,
        });
        return;
      }
      if (data.text) {
        const replyMs = Math.max(900, Math.round(((data as { reply_duration_s?: number }).reply_duration_s ?? 1.2) * 1000) + 550);
        this.deafen(replyMs);
        this.patch({
          transcribing: false,
          heard: data.text,
          actionSummary: data.summary || '',
          inferMs: data.infer_ms ?? null,
          error: null,
        });
      } else {
        this.patch({ transcribing: false });
      }
    } catch (err) {
      this.patch({
        transcribing: false,
        error: err instanceof Error ? err.message : 'Network error talking to local Whisper.',
      });
    }
  }

  private tick = (): void => {
    const lvl = this.readLevel();
    const normLevel = Math.min(1, lvl * 9);
    if (Math.abs(normLevel - this.state.level) > 0.03) {
      this.patch({ level: normLevel });
    }
    if (!this.state.listening || this.state.transcribing) return;

    const now = performance.now();
    if (now < this.vad.deafUntil) {
      if (this.vad.active) {
        this.vad.active = false;
        void this.stopRecorder();
        this.patch({ capturing: false });
      }
      this.vad.loud = 0;
      return;
    }

    if (!this.vad.active) {
      this.vad.floor += (lvl - this.vad.floor) * (lvl < this.vad.floor ? 0.2 : 0.012);
      const onThresh = Math.max(VAD_ON_MIN, this.vad.floor * VAD_ON_FACTOR);
      this.vad.loud = lvl > onThresh ? this.vad.loud + 1 : 0;
      if (this.vad.loud >= VAD_ATTACK_TICKS) {
        this.vad = {
          ...this.vad,
          active: true,
          startedAt: now,
          lastVoiceAt: now,
          voicedMs: VAD_ATTACK_TICKS * VAD_TICK_MS,
          loud: 0,
        };
        this.startRecorder();
        this.patch({ capturing: true, error: null });
      }
      return;
    }

    const offThresh = Math.max(VAD_OFF_MIN, this.vad.floor * VAD_OFF_FACTOR);
    if (lvl > offThresh) {
      this.vad.lastVoiceAt = now;
      this.vad.voicedMs += VAD_TICK_MS;
    }
    const silent = now - this.vad.lastVoiceAt > VAD_HANGOVER_MS;
    const tooLong = now - this.vad.startedAt > MAX_UTTERANCE_MS;
    if (silent || tooLong) {
      this.vad.active = false;
      const voiced = this.vad.voicedMs;
      this.patch({ capturing: false });
      void this.stopRecorder().then((blob) => {
        if (blob && voiced >= VAD_MIN_VOICED_MS) {
          void this.uploadClip(blob);
        }
      });
    }
  };

  setLocked(locked: boolean): void {
    if (locked) {
      if (this.state.listening) this.stopListening();
      if (!this.state.locked) this.patch({ locked: true });
    } else if (this.state.locked) {
      this.patch({ locked: false, heard: '', actionSummary: '', error: null });
    }
  }

  async startListening(): Promise<void> {
    if (this.state.listening || this.state.locked) return;
    try {
      await this.openMic();
    } catch (err) {
      this.patch({
        listening: false,
        error: err instanceof Error ? err.message : 'Microphone permission blocked.',
      });
      return;
    }
    this.vad = {
      floor: 0.006,
      loud: 0,
      active: false,
      startedAt: 0,
      lastVoiceAt: 0,
      voicedMs: 0,
      deafUntil: performance.now() + 250,
    };
    if (this.timer === undefined) {
      this.timer = window.setInterval(this.tick, VAD_TICK_MS);
    }
    this.patch({ listening: true, error: null });
  }

  stopListening(): void {
    this.vad.active = false;
    void this.stopRecorder();
    if (this.timer !== undefined) {
      window.clearInterval(this.timer);
      this.timer = undefined;
    }
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    if (this.audioCtx) {
      void this.audioCtx.close();
      this.audioCtx = null;
    }
    this.analyser = null;
    this.samples = null;
    this.patch({ listening: false, capturing: false, level: 0 });
  }

  /** Keep hands-free VAD deaf for `ms` while Vektor is talking over speakers. */
  deafen(ms: number): void {
    const until = performance.now() + Math.max(300, ms);
    if (until > this.vad.deafUntil) this.vad.deafUntil = until;
    if (this.vad.active) {
      this.vad.active = false;
      void this.stopRecorder();
      this.patch({ capturing: false });
    }
  }

  async toggle(): Promise<void> {
    if (this.state.listening) {
      this.stopListening();
    } else {
      await this.startListening();
    }
  }
}

export const voiceClient = new LocalVoiceClient();
