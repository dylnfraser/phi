"""Fern's helper for the Caramel-2 voice (https://github.com/naklecha/caramel-2).

Fern writes this file next to a Caramel-2 install and runs it with that
install's Python. It keeps the model loaded, speaks sentences as Fern sends
them, and plays each one as soon as enough of it is ready to play without a
gap, while the next sentence is generated.

Protocol (one JSON object per line):
  stdin:  {"say": "text", "id": 3}   queue a sentence
          {"stop": true}             drop everything queued and stop playing
  stdout: ready                      the model is loaded and warmed up
          done 3                     sentence 3 finished playing (or was dropped)
          error 3 <message>          sentence 3 couldn't be spoken
"""

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

SAMPLE_RATE = 48000
# Quality levels (`caramel_quality`): flow steps, and whether each sentence
# gets Caramel-2's mastering pass (filtering and loudness, as its CLI does).
# More steps sound smoother and less strained, but take longer; mastering
# needs the whole sentence, so "best" plays each sentence once it's made.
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


def main() -> None:
    install = Path(sys.argv[1])
    voice = sys.argv[2] if len(sys.argv) > 2 else "caramel-2-female"
    steps, master = QUALITY.get(sys.argv[3] if len(sys.argv) > 3 else "best", QUALITY["best"])
    sys.path.insert(0, str(install))
    import mlx.core as mx
    import numpy as np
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
                if master:
                    # Mastered as a whole, then played.
                    made = [c for c in chunks(text) if gen == generation[0]]
                    if made and gen == generation[0]:
                        whole = caramel._master_audio(np.concatenate(made), SAMPLE_RATE)
                        whole = np.asarray(whole, dtype=np.float32)
                        total = len(whole) / SAMPLE_RATE
                        audio.put(("chunk", whole, True))
                    made = []
                for c in ([] if master else chunks(text)):
                    if gen != generation[0]:
                        break
                    total += len(c) / SAMPLE_RATE
                    audio.put(("chunk", c, total >= head_start))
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
