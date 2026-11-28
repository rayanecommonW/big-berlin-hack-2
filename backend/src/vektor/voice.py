"""100% local offline voice stack: Silero VAD + MLX Whisper Large v3 Turbo + Kokoro-82M neural TTS."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import VektorConfig

log = logging.getLogger("vektor.voice")

SAMPLE_RATE = 16000

VOICE_PRESETS: dict[str, str] = {
    "am_puck": "Puck (playful)",
    "am_fenrir": "Fenrir (bold)",
    "am_michael": "Michael (smooth)",
    "af_heart": "Heart (warm)",
}

# Pre-warmed callouts cached to disk so "Kobe!" plays with 0 ms latency at throw time
PREWARM_LINES: tuple[str, ...] = (
    "Kobe!",
    "Fake out!",
    "Alright, bet, I'm gonna throw it, man. Get ready to catch!",
    "Alright, bet, grabbing the paper first. Get ready to catch!",
    "Got it! Finding you now.",
    "Stopping now.",
)

_EXTENSIONS = {
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mp4": ".mp4",
    "video/mp4": ".mp4",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/flac": ".flac",
}

_ALWAYS_HALLUCINATED = frozenset(
    line.strip()
    for line in """
    thanks for watching
    thank you for watching
    thank you so much for watching
    thank you very much for watching
    please subscribe
    like and subscribe
    subtitles by the amaraorg community
    see you in the next video
    see you next time
    music
    applause
    laughter
    silence
    blank audio
    blankaudio
    inaudible
    no audio
    """.strip().splitlines()
    if line.strip()
)

_WEAK_HALLUCINATED = frozenset(
    "thank you|thanks|bye|goodbye|you|so|oh|okay|ok|yeah|yes|no|hmm|uh|um|i|the|and|it".split("|")
)

_BRACKETED = re.compile(r"[\[(（【♪*][^\])）】♪*]*[\])）】♪*]")


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else None)


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(max(1, w.getframerate()))
    except Exception:
        return 0.6


@dataclass
class VoiceTranscript:
    text: str = ""
    raw_text: str = ""
    rejected: str | None = None
    audio_s: float = 0.0
    speech_s: float = 0.0
    decode_ms: float = 0.0
    infer_ms: float = 0.0
    language: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class VoiceIntent:
    kind: str  # "mission" | "stop" | "rest" | "grab" | "snapshot" | "ignore"
    mission: str = "throw_person"
    user_cmd: str = ""
    grab_first: bool = False
    assume_holding: bool = True
    rear_mode: bool = True
    reply: str = ""
    summary: str = ""


def parse_voice_intent(text: str, *, is_holding: bool, default_rear: bool = True) -> VoiceIntent:
    """Fast 100% local intent router: converts spoken phrases directly into Vektor arm actions + punchy replies."""
    clean = _norm(text)
    if not clean:
        return VoiceIntent(kind="ignore", summary="empty")
    words = set(clean.split())

    # 1) Immediate safety stop (highest priority!)
    if any(w in words for w in ("stop", "freeze", "halt", "abort", "cancel")) and "dont stop" not in clean and "don t stop" not in clean:
        return VoiceIntent(kind="stop", reply="Stopping now.", summary="Emergency stop")

    # 2) Park / rest / sleep
    if any(w in words for w in ("park", "rest", "sleep", "fold", "relax", "down")):
        return VoiceIntent(kind="rest", reply="Alright, folding back to rest.", summary="Park and relax")

    # 3) Instant camera screenshot
    if any(p in clean for p in ("screenshot", "take a photo", "take a picture", "snap a pic", "snapshot")):
        return VoiceIntent(kind="snapshot", reply="Snapped it. Check History.", summary="Save wrist snapshot")

    wants_high = any(w in clean for w in ("high", "lob", "arc", "cloche", "moon", "rainbow"))
    wants_flat = any(w in clean for w in ("flat", "fast", "hard", "laser", "straight", "quick"))
    wants_fake = any(w in clean for w in ("fake", "dry", "pretend", "practice", "mime", "dont throw", "don t throw"))
    wants_bin = any(w in words for w in ("bin", "trash", "trashcan", "basket", "garbage", "bucket"))
    wants_pick = any(p in clean for p in ("pick", "grab", "fetch", "get the paper", "take the paper", "pick up"))
    wants_shoot = any(
        w in words for w in ("shoot", "throw", "fire", "send", "launch", "toss", "lob", "yeet", "pass", "hit", "chuck")
    ) or wants_fake
    wants_track = any(p in clean for p in ("look at me", "track", "follow", "aim", "find me", "watch me", "stare"))
    rear = False if ("front" in words or "forward" in words) else default_rear

    style_hint = "fake dry" if wants_fake else ("flat" if wants_flat else ("high en cloche" if wants_high or not wants_flat else "normal"))

    # 4) Shoot / throw commands (e.g. "hey shoot at me", "throw it at me", "pick it up and lob it")
    if wants_shoot or wants_bin:
        mission = "throw_bin" if wants_bin else "throw_person"
        grab_first = wants_pick or (not is_holding and not wants_fake)
        assume_holding = not grab_first
        cmd = f"{text.strip()} {style_hint}".strip()
        if wants_fake:
            reply = "Alright, bet, running a fake out."
            summary = "Aim and fake throw"
        elif wants_bin:
            reply = (
                "Alright, bet, grabbing the paper and aiming for the bin."
                if grab_first
                else "Bet, lining up the bin right now."
            )
            summary = "Pick up and throw to bin" if grab_first else "Aim and throw to bin"
        elif grab_first:
            reply = random.choice(  # noqa: S311
                (
                    "Alright, bet, grabbing the paper first. Get ready to catch!",
                    "Bet, let me grab it and throw it to you. Get ready to catch!",
                )
            )
            summary = "Pick up paper, aim, and shoot"
        else:
            reply = random.choice(  # noqa: S311
                (
                    "Alright, bet, I'm gonna throw it, man. Get ready to catch!",
                    "Bet, locking on. Get ready to catch!",
                )
            )
            summary = "Look, aim, and shoot"
        return VoiceIntent(
            kind="mission",
            mission=mission,
            user_cmd=cmd,
            grab_first=grab_first,
            assume_holding=assume_holding,
            rear_mode=rear,
            reply=reply,
            summary=summary,
        )

    # 5) Pick up only
    if wants_pick:
        return VoiceIntent(kind="grab", reply="Alright, bet, grabbing the paper.", summary="Pick up paper from desk")

    # 6) Look / track / aim only
    if wants_track:
        return VoiceIntent(
            kind="mission",
            mission="track_only",
            user_cmd=text.strip(),
            grab_first=False,
            assume_holding=True,
            rear_mode=rear,
            reply="Got eyes on you. Tell me when to shoot.",
            summary="Look and track face in 3D",
        )

    # 7) Friendly wake phrase ("hey vektor", "you ready") -> quick track look
    if any(w in words for w in ("vektor", "vector", "robot", "hey", "yo")):
        return VoiceIntent(
            kind="mission",
            mission="track_only",
            user_cmd=text.strip(),
            grab_first=False,
            assume_holding=True,
            rear_mode=rear,
            reply="Yo, I'm ready. Tell me when to send it.",
            summary="Look around and track face",
        )

    return VoiceIntent(kind="ignore", summary="Heard speech, no robot command")


def decode_audio(data: bytes, mime: str | None = None) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=np.float32)
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for local audio decoding")
    suffix = _EXTENSIONS.get((mime or "").split(";")[0].strip().lower(), ".webm")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(  # noqa: S603
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                tmp_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=20,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    if proc.returncode != 0 and not proc.stdout:
        msg = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(f"ffmpeg decode failed: {' | '.join(msg[-2:])}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def speech_stats(audio: np.ndarray) -> tuple[float, float, float]:
    frame = int(SAMPLE_RATE * 0.03)
    count = len(audio) // frame
    if count == 0:
        return 0.0, -120.0, -120.0
    frames = audio[: count * frame].reshape(count, frame)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-7))
    floor = float(np.percentile(db, 10))
    loud = float(np.percentile(db, 95))
    threshold = max(-50.0, floor + 9.0)
    return float(np.sum(db > threshold)) * 0.03, loud, floor


class SileroVAD:
    """2 MB local ONNX voice-activity detector so servo whine and table knocks never trigger Whisper."""

    WINDOW = 512
    CONTEXT = 64

    def __init__(self, model_path: Path) -> None:
        self.path = model_path
        self._session = None
        self._failed = False

    def _load(self):
        if self._session is None and not self._failed:
            if not self.path.is_file():
                self._failed = True
                log.info("Silero VAD file not found at %s (using energy gate)", self.path)
                return None
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                opts.log_severity_level = 3
                self._session = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
            except Exception as exc:
                self._failed = True
                log.warning("Silero VAD load failed (%s); falling back to energy gate", exc)
        return self._session

    @property
    def available(self) -> bool:
        return self.path.is_file() and not self._failed

    def speech_seconds(self, audio: np.ndarray, threshold: float = 0.45) -> tuple[float, float] | None:
        session = self._load()
        if session is None:
            return None
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, self.CONTEXT), dtype=np.float32)
        rate = np.array(SAMPLE_RATE, dtype=np.int64)
        hits, peak = 0, 0.0
        for start in range(0, len(audio), self.WINDOW):
            chunk = audio[start : start + self.WINDOW]
            if len(chunk) < self.WINDOW:
                chunk = np.pad(chunk, (0, self.WINDOW - len(chunk)))
            frame = np.concatenate([context, chunk[None, :].astype(np.float32)], axis=1)
            out, state = session.run(None, {"input": frame, "state": state, "sr": rate})
            context = frame[:, -self.CONTEXT :]
            prob = float(out[0][0])
            peak = max(peak, prob)
            if prob >= threshold:
                hits += 1
        return hits * self.WINDOW / SAMPLE_RATE, peak


class LocalKokoroTTS:
    """Self-hosted Kokoro-82M neural TTS with disk cache + instant afplay output (falls back to macOS say)."""

    def __init__(self, cfg: VektorConfig) -> None:
        self.cfg = cfg
        self.model_path = cfg.kokoro_dir / "kokoro-v1.0.onnx"
        self.voices_path = cfg.kokoro_dir / "voices-v1.0.bin"
        self.cache_dir = cfg.recordings_dir.parent / "tts_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.voice = cfg.tts_voice if cfg.tts_voice in VOICE_PRESETS else "am_puck"
        self.speed = cfg.tts_speed
        self.muted = False
        self._kokoro = None
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vektor-tts")
        self._play_proc: subprocess.Popen | None = None
        self.provider: str = "kokoro" if self.kokoro_available else ("say" if shutil.which("say") else "none")
        self.warmed = False
        self.speaking_until: float = 0.0
        self.last_spoken: str = ""

    @property
    def kokoro_available(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    def _load_kokoro(self):
        with self._lock:
            if self._kokoro is None and self.kokoro_available:
                from kokoro_onnx import Kokoro

                logging.getLogger("phonemizer").setLevel(logging.ERROR)
                self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
            return self._kokoro

    def _cache_path(self, text: str, voice: str) -> Path:
        key = hashlib.sha1(f"v2:{voice}:{self.speed:.2f}:{text.strip()}".encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        return self.cache_dir / f"{key}.wav"

    def synthesize(self, text: str, voice: str | None = None) -> tuple[Path | None, float, float]:
        """Synthesize (or reuse cached) mono WAV for `text`. Returns (path, duration_s, synth_ms)."""
        clean = text.strip()
        if not clean:
            return None, 0.0, 0.0
        v = voice or self.voice
        out = self._cache_path(clean, v)
        if out.is_file() and out.stat().st_size > 128:
            return out, _wav_duration(out), 0.0

        # Fix espeak-ng pronunciation so "Kobe" speaks as 2-syllable "kˈoʊbi" ("KOH-bee"), not "kohb"!
        tts_text = re.sub(r"\bkobe\b", "Koby", clean, flags=re.IGNORECASE)

        t0 = time.perf_counter()
        tmp = out.with_suffix(".tmp.wav")
        if self.kokoro_available:
            try:
                import soundfile as sf

                kokoro = self._load_kokoro()
                if kokoro is not None:
                    samples, sr = kokoro.create(tts_text, voice=v, speed=self.speed, lang="en-us")
                    if len(samples) > 0:
                        sf.write(str(tmp), samples, sr, subtype="PCM_16", format="WAV")
                        os.replace(tmp, out)
                        self.provider = "kokoro"
                        self.warmed = True
                        return out, len(samples) / float(sr), (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                log.warning("Kokoro TTS failed (%s); falling back to macOS say", exc)

        say_bin = shutil.which("say")
        if say_bin:
            try:
                subprocess.run(  # noqa: S603
                    [say_bin, "--file-format=WAVE", "--data-format=LEI16@24000", "-o", str(tmp), "--", clean],
                    check=True,
                    capture_output=True,
                    timeout=20,
                )
                os.replace(tmp, out)
                self.provider = "say"
                self.warmed = True
                return out, _wav_duration(out), (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                log.debug("macOS say synth failed: %s", exc)
        return None, 0.0, 0.0

    def warm(self) -> float:
        t0 = time.perf_counter()
        for line in PREWARM_LINES:
            try:
                self.synthesize(line)
            except Exception as exc:
                log.debug("TTS prewarm skipped line: %s", exc)
                break
        ms = (time.perf_counter() - t0) * 1000.0
        if self.warmed:
            log.info("Local Kokoro TTS (%s, voice=%s) warmed + cached %d lines in %.0f ms", self.provider, self.voice, len(PREWARM_LINES), ms)
        return ms

    def play_wav(self, path: Path, duration_s: float, text: str) -> None:
        if self.muted or not path.is_file():
            return
        afplay = shutil.which("afplay")
        if not afplay:
            return
        try:
            if self._play_proc is not None and self._play_proc.poll() is None:
                self._play_proc.terminate()
            self._play_proc = subprocess.Popen(  # noqa: S603
                [afplay, str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.last_spoken = text
            self.speaking_until = time.monotonic() + max(0.35, duration_s)
        except Exception as exc:
            log.debug("afplay playback skipped: %s", exc)

    def stop_playback(self) -> None:
        if self._play_proc is not None and self._play_proc.poll() is None:
            try:
                self._play_proc.terminate()
            except Exception as exc:
                log.debug("Could not stop playback: %s", exc)
        self.speaking_until = 0.0

    async def aspeak(self, text: str, *, wait: bool = False) -> dict[str, Any]:
        """Synthesize off the event loop and play immediately through local speakers."""
        if not text or self.muted:
            return {"ok": True, "spoken": False, "text": text, "duration_s": 0.0}
        loop = asyncio.get_running_loop()
        path, dur, synth_ms = await loop.run_in_executor(self._executor, self.synthesize, text)
        if path is None:
            return {"ok": False, "spoken": False, "text": text, "duration_s": 0.0}
        self.play_wav(path, dur, text)
        if wait and dur > 0:
            await asyncio.sleep(min(2.5, dur))
        return {
            "ok": True,
            "spoken": True,
            "text": text,
            "duration_s": round(dur, 2),
            "synth_ms": round(synth_ms, 1),
            "provider": self.provider,
            "voice": self.voice,
        }

    def close(self) -> None:
        self.stop_playback()
        self._executor.shutdown(wait=False, cancel_futures=True)


class LocalVoiceEngine:
    """100% offline Apple Silicon MLX Whisper + Silero VAD + Kokoro-82M neural TTS."""

    INITIAL_PROMPT = "Hey Vektor, shoot at me, throw it at me, throw high en cloche, pick up paper, track me, throw to bin, fake throw, park, stop."

    def __init__(self, cfg: VektorConfig) -> None:
        self.cfg = cfg
        self.model_dir = cfg.whisper_model_dir
        self.vad = SileroVAD(cfg.silero_vad_path)
        self.tts = LocalKokoroTTS(cfg)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vektor-stt")
        self._warmed = False
        self._warming = False
        self._error: str | None = None
        self.warm_ms: float | None = None
        self.last_heard: str = ""
        self.last_intent: str = ""

    @property
    def model_available(self) -> bool:
        return self.model_dir.is_dir() and (self.model_dir / "config.json").is_file()

    @property
    def is_speaking(self) -> bool:
        return time.monotonic() < self.tts.speaking_until

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.model_available and self._error is None,
            "warmed": self._warmed,
            "warming": self._warming,
            "model": self.model_dir.name if self.model_available else "missing",
            "vad_online": self.vad.available,
            "tts_online": self.tts.provider != "none",
            "tts_provider": self.tts.provider,
            "tts_voice": self.tts.voice,
            "tts_voices": VOICE_PRESETS,
            "tts_muted": self.tts.muted,
            "speaking": self.is_speaking,
            "last_spoken": self.tts.last_spoken,
            "warm_ms": round(self.warm_ms, 1) if self.warm_ms is not None else None,
            "last_heard": self.last_heard,
            "last_intent": self.last_intent,
            "error": self._error,
        }

    def warm(self) -> float:
        if self._warmed:
            return 0.0
        self._warming = True
        try:
            t0 = time.perf_counter()
            if self.model_available:
                rng = np.random.default_rng(0)
                noise = (rng.standard_normal(SAMPLE_RATE) * 1e-3).astype(np.float32)
                self.vad.speech_seconds(noise)
                self._infer(noise)
            self.tts.warm()
            self.warm_ms = (time.perf_counter() - t0) * 1000.0
            self._warmed = True
            self._error = None
            log.info("Local voice stack warmed (STT=%s, TTS=%s/%s) in %.0f ms", self.model_dir.name, self.tts.provider, self.tts.voice, self.warm_ms)
            return self.warm_ms
        except Exception as exc:
            self._error = str(exc)
            log.warning("Local voice warm-up failed: %s", exc)
            return 0.0
        finally:
            self._warming = False

    async def awarm(self) -> float:
        return await asyncio.get_running_loop().run_in_executor(self._executor, self.warm)

    def close(self) -> None:
        self.tts.close()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _infer(self, audio: np.ndarray) -> dict[str, Any]:
        import mlx_whisper

        return mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=str(self.model_dir),
            language="en",
            task="transcribe",
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=self.INITIAL_PROMPT,
            without_timestamps=True,
            verbose=None,
        )

    def transcribe(self, data: bytes, mime: str | None = None) -> VoiceTranscript:
        t0 = time.perf_counter()
        audio = decode_audio(data, mime)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        res = VoiceTranscript(audio_s=len(audio) / SAMPLE_RATE, decode_ms=decode_ms)
        if res.audio_s < 0.22:
            res.rejected = "too_short"
            return res

        speech_s, loud_db, floor_db = speech_stats(audio)
        res.speech_s = speech_s
        res.detail.update(loud_db=round(loud_db, 1), floor_db=round(floor_db, 1))
        if loud_db < -50.0 or speech_s < 0.14:
            res.rejected = "silence"
            return res

        t_inf = time.perf_counter()
        voiced = self.vad.speech_seconds(audio)
        if voiced is not None:
            res.speech_s = voiced[0]
            res.detail.update(vad_s=round(voiced[0], 2), vad_peak=round(voiced[1], 2))
            if voiced[0] < 0.12:
                res.rejected = "no_voice"
                res.infer_ms = (time.perf_counter() - t_inf) * 1000.0
                return res
            speech_s = voiced[0]

        if not self.model_available:
            res.rejected = "model_missing"
            return res

        out = self._infer(audio)
        self._warmed = True
        res.infer_ms = (time.perf_counter() - t_inf) * 1000.0
        res.language = out.get("language")
        res.raw_text = (out.get("text") or "").strip()

        kept: list[str] = []
        worst_no_speech, worst_logprob = 0.0, 0.0
        for seg in out.get("segments") or []:
            no_sp = float(seg.get("no_speech_prob", 0.0))
            lp = float(seg.get("avg_logprob", 0.0))
            ratio = float(seg.get("compression_ratio", 1.0))
            txt = (seg.get("text") or "").strip()
            if not txt or no_sp > 0.8 or lp < -1.5 or ratio > 2.6:
                continue
            kept.append(txt)
            worst_no_speech = max(worst_no_speech, no_sp)
            worst_logprob = min(worst_logprob, lp)

        text = re.sub(r"\s+", " ", _BRACKETED.sub(" ", " ".join(kept))).strip()
        if not text:
            res.rejected = "no_speech"
            return res
        norm = _norm(text)
        if not norm or norm in _ALWAYS_HALLUCINATED:
            res.rejected = "hallucination"
            return res
        if len(norm) > 6 and norm in _norm(self.INITIAL_PROMPT) and (speech_s < 0.35 or worst_logprob < -0.4):
            res.rejected = "prompt_echo"
            return res
        if norm in _WEAK_HALLUCINATED and (speech_s < 0.25 or worst_no_speech > 0.35 or worst_logprob < -0.8):
            res.rejected = "hallucination"
            return res

        res.text = text
        self.last_heard = text
        return res

    async def atranscribe(self, data: bytes, mime: str | None = None) -> VoiceTranscript:
        return await asyncio.get_running_loop().run_in_executor(self._executor, self.transcribe, data, mime)

    async def speak(self, text: str, *, wait: bool = False) -> dict[str, Any]:
        return await self.tts.aspeak(text, wait=wait)

    def stop_speaking(self) -> None:
        self.tts.stop_playback()
