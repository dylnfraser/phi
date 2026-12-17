"""Fern's helper for the Caramel-2 voice (https://github.com/naklecha/caramel-2).

Fern writes this file next to a Caramel-2 install and runs it with that
install's Python. It keeps the model loaded, speaks sentences as Fern sends
them, and plays each one as soon as enough of it is ready to play without a
gap, while the next sentence is generated.

Protocol (one JSON object per line):
  stdin:  {"say": "text", "id": 3}   queue a sentence
          {"stop": true}             drop everything queued and stop playing
  stdout: loading                    the model is loading (progress, for Fern to show)
          warming                    the model is loaded and warming up
          ready                      the model is loaded and warmed up
          done 3                     sentence 3 finished playing (or was dropped)
          error 3 <message>          sentence 3 couldn't be spoken
"""

import json
import math
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from scipy import ndimage, signal

SAMPLE_RATE = 48000
# Quality levels (`caramel_quality`): flow steps, and whether each sentence
# gets Caramel-2's mastering pass (filtering, an Opus pass, and loudness, as
# its CLI does). More steps sound smoother and less strained, but take
# longer. Mastering runs as the audio is made (`StreamMaster`), so "best"
# starts playing as soon as the rest will be ready in time, like the others.
QUALITY = {
    "fast": (7, False),
    "balanced": (10, False),
    "high": (16, False),
    "best": (16, True),
}
# A fixed seed: the default one ended cleanly in listening tests, while other
# seeds sometimes added a stray sound after the last word.
SEED = 697
# Silence around each sentence: ffplay clips the very start while it opens
# the audio device, and can exit before the last of the audio has played,
# which cut syllables off short replies.
PAD_BEFORE = 0.15
PAD_AFTER = 0.35
# A short pause before each sentence: without it, the first word of a short
# line ("timer set for ...") came out slurred.
LEAD_IN = "<p:200> "



class StreamMaster:
    """Caramel-2's mastering (its `_master_audio`), a chunk at a time, so a
    sentence can play while it's made: the same EQ (filter state carried
    between chunks), the same Opus pass through one ffmpeg pipeline, and a
    loudness gain measured on the first stretch of audio, not the whole."""

    GAIN_WINDOW = 1.2   # seconds of audio the loudness gain is measured on
    TARGET_LUFS = -16.0
    CEILING = 10.0 ** (-1.35 / 20.0)
    OPUS_SCALE = 0.5

    def __init__(self, rate):
        self.rate = rate
        self.sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
        self.zi_hp = np.zeros((self.sos.shape[0], 2))
        w = 2.0 * math.pi * 2700.0 / rate
        a = 10.0 ** (1.0 / 40.0)
        alpha = math.sin(w) / 1.6
        mid = -2.0 * math.cos(w)
        self.b = [1.0 + alpha * a, mid, 1.0 - alpha * a]
        self.a = [1.0 + alpha / a, mid, 1.0 - alpha / a]
        self.zi_eq = np.zeros(2)
        self.out = queue.Queue()
        self.gain = None
        self.held = []
        ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
        ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
        try:
            self.enc = subprocess.Popen(
                ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                            "-frame_duration", "20", "-vbr", "on", "-page_duration", "20000",
                            "-flush_packets", "1", "-f", "ogg", "-"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.dec = subprocess.Popen(
                ff + ["-probesize", "32", "-analyzeduration", "0", "-fflags", "nobuffer",
                      "-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-flush_packets", "1", "-"],
                stdin=self.enc.stdout, stdout=subprocess.PIPE)
            self.enc.stdout.close()
        except OSError:
            self.enc = self.dec = None
        self.fed = 0
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def feed(self, chunk):
        x = np.asarray(chunk, dtype=np.float64)
        y, self.zi_hp = signal.sosfilt(self.sos, x, zi=self.zi_hp)
        y, self.zi_eq = signal.lfilter(self.b, self.a, y, zi=self.zi_eq)
        self.fed += len(y)
        if self.enc is None:
            self.out.put(y)
            return
        try:
            self.enc.stdin.write((y * self.OPUS_SCALE).astype("<f4").tobytes())
            self.enc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def finish(self):
        if self.enc is None:
            self.out.put(None)
        else:
            try:
                self.enc.stdin.close()
            except OSError:
                pass

    def close(self):
        """Stop early (the sentence was dropped)."""
        for proc in (self.enc, self.dec):
            if proc is not None:
                proc.kill()

    def _read(self):
        if self.enc is None:
            return
        got = 0
        while True:
            data = self.dec.stdout.read(4096 * 4)
            if not data:
                break
            y = np.frombuffer(data[: len(data) // 4 * 4], "<f4").astype(np.float64) / self.OPUS_SCALE
            self.out.put(y)
        self.dec.wait()
        self.enc.wait()
        self.out.put(None)

    def _gain_for(self, y):
        padded = np.pad(y, (0, max(0, round(self.rate * 0.4) - len(y))))
        with np.errstate(divide="ignore", invalid="ignore"):
            before = float(pyln.Meter(self.rate).integrated_loudness(padded))
        if not np.isfinite(before) or before <= -55.0:
            return 0.0
        return min(24.0, self.TARGET_LUFS - before)

    def _level(self, y):
        size = self.rate // 1000
        if len(y) == 0:
            return y
        factor = 10.0 ** (self.gain / 20.0)
        peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
        trim = np.minimum(0.0, 20.0 * np.log10(self.CEILING / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((self.gain + env) / 20.0))
        else:
            out = y * factor
        return np.clip(out, -self.CEILING, self.CEILING).astype(np.float32)

    def chunks(self, block=False):
        """Mastered audio ready so far (or, with block, until the end)."""
        while True:
            try:
                y = self.out.get(block=block)
            except queue.Empty:
                return
            if y is None:
                if self.gain is None and self.held:
                    whole = np.concatenate(self.held)
                    self.gain = self._gain_for(whole)
                    self.held = []
                    yield self._level(whole)
                return
            if self.gain is None:
                self.held.append(y)
                if sum(len(h) for h in self.held) >= self.GAIN_WINDOW * self.rate:
                    whole = np.concatenate(self.held)
                    self.held = []
                    self.gain = self._gain_for(whole)
                    yield self._level(whole)
                continue
            yield self._level(y)


def main() -> None:
    install = Path(sys.argv[1])
    voice = sys.argv[2] if len(sys.argv) > 2 else "caramel-2-female"
    steps, master = QUALITY.get(sys.argv[3] if len(sys.argv) > 3 else "best", QUALITY["best"])
    sys.path.insert(0, str(install))
    print("loading", flush=True)
    import mlx.core as mx
    import caramel

    engine = caramel.CaramelEngine(install / "weights")
    if voice not in caramel.VOICES:
        voice = caramel.VOICES[0]

    def chunks(text):
        """Audio for `text`, 320 ms at a time, as float32 mono."""
        state = {}
        pending = []
        for patch in engine._patches(LEAD_IN + text, voice, SEED, steps, "normal", "cosine125_180"):
            pending.append(patch)
            if len(pending) == 2:
                yield np.asarray(engine.vocoder.decode(mx.concatenate(pending, axis=1), state),
                                 dtype=np.float32).reshape(-1)
                pending.clear()
        if pending:
            yield np.asarray(engine.vocoder.decode(pending[0], state), dtype=np.float32).reshape(-1)

    # Warm up (the first sentence otherwise takes several seconds), and
    # measure how fast audio is made, to know how much to buffer.
    print("warming", flush=True)
    started = time.perf_counter()
    made = sum(len(c) for c in chunks("okay, ready.")) / SAMPLE_RATE
    speed = max(0.3, made / max(time.perf_counter() - started, 1e-3))

    out_lock = threading.Lock()
    debug = bool(__import__("os").environ.get("FERN_CARAMEL_DEBUG"))
    t_start = time.perf_counter()

    def log(msg: str) -> None:
        if debug:
            sys.stderr.write(f"[{time.perf_counter() - t_start:6.2f}] {msg}\n")
            sys.stderr.flush()

    log(f"warm, speed x{speed:.2f}, {steps} steps{', mastered' if master else ''}")

    def say(line: str) -> None:
        with out_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    jobs: "queue.Queue[tuple[int, str, int]]" = queue.Queue()
    playlist: "queue.Queue[tuple[int, int, queue.Queue]]" = queue.Queue()
    generation = [0]
    player = [None]

    def generate() -> None:
        nonlocal speed
        while True:
            sid, text, gen = jobs.get()
            audio: "queue.Queue" = queue.Queue()
            playlist.put((sid, gen, audio))
            if gen != generation[0]:
                audio.put(None)
                continue
            try:
                # Roughly how long the sentence will be, to start playing once
                # the rest will be ready before it's needed.
                expected = max(1.0, len(text) / 14.0)
                head_start = max(0.6, expected * (1.0 - min(speed, 1.0)) + 0.3)
                t0 = time.perf_counter()
                total = 0.0
                mastering = StreamMaster(SAMPLE_RATE) if master else None
                for c in chunks(text):
                    if gen != generation[0]:
                        break
                    if mastering is None:
                        made = [c]
                    else:
                        mastering.feed(c)
                        made = list(mastering.chunks())
                    for m in made:
                        total += len(m) / SAMPLE_RATE
                        audio.put(("chunk", m, total >= head_start))
                if mastering is not None:
                    if gen != generation[0]:
                        mastering.close()
                    mastering.finish()
                    for m in mastering.chunks(block=True):
                        total += len(m) / SAMPLE_RATE
                        audio.put(("chunk", m, total >= head_start))
                took = time.perf_counter() - t0
                log(f"{sid} made {total:.1f}s in {took:.1f}s (head start {head_start:.1f}s)")
                if total > 0.5 and took > 0:
                    speed = 0.7 * speed + 0.3 * (total / took)
                audio.put(None)
            except Exception as e:  # noqa: BLE001 - report and keep serving
                audio.put(("error", str(e), True))
                audio.put(None)

    def silence(seconds: float) -> bytes:
        return np.zeros(int(SAMPLE_RATE * seconds), dtype=np.float32).tobytes()

    def start_player():
        """ffplay reading raw audio, with a little silence first."""
        proc = subprocess.Popen(
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
             "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ch_layout", "mono", "-i", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            proc.stdin.write(silence(PAD_BEFORE))
        except (BrokenPipeError, OSError):
            pass
        return proc

    def play() -> None:
        while True:
            sid, gen, audio = playlist.get()
            buffered = []
            proc = None
            failed = None
            while True:
                item = audio.get()
                if item is None:
                    break
                kind, data, ready = item
                if kind == "error":
                    failed = data
                    continue
                if gen != generation[0]:
                    continue
                if proc is None:
                    buffered.append(data)
                    if not ready:
                        continue
                    proc = start_player()
                    player[0] = proc
                    log(f"{sid} playing after {sum(len(b) for b in buffered) / SAMPLE_RATE:.1f}s buffered")
                    data = np.concatenate(buffered)
                    buffered = []
                try:
                    proc.stdin.write(data.tobytes())
                except (BrokenPipeError, OSError):
                    pass
            # A short sentence may finish before the head start: play it now.
            if proc is None and buffered and gen == generation[0]:
                proc = start_player()
                player[0] = proc
                log(f"{sid} playing whole")
                try:
                    proc.stdin.write(np.concatenate(buffered).tobytes())
                except (BrokenPipeError, OSError):
                    pass
            if proc is not None:
                try:
                    proc.stdin.write(silence(PAD_AFTER))
                except (BrokenPipeError, OSError):
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                proc.wait()
                player[0] = None
            say(f"error {sid} {failed}" if failed else f"done {sid}")

    threading.Thread(target=generate, daemon=True).start()
    threading.Thread(target=play, daemon=True).start()
    say("ready")

    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("stop"):
            generation[0] += 1
            proc = player[0]
            if proc is not None:
                proc.kill()
        elif isinstance(msg.get("say"), str):
            jobs.put((int(msg.get("id", 0)), msg["say"], generation[0]))


if __name__ == "__main__":
    main()
