# The Caramel-2 voice (optional)

[Caramel-2](https://github.com/naklecha/caramel-2) is a natural-sounding local text-to-speech model (Apache 2.0, 1.1B parameters, two English voices) built for Apple Silicon Macs. With `tts_engine = "caramel"`, Fern speaks replies with it instead of the system voice.

## Install

Needs Python 3.12 and ffmpeg (`brew install python@3.12 ffmpeg`). About 2.7 GB on disk.

```sh
git clone --depth 1 https://github.com/naklecha/caramel-2.git ~/.local/share/fern/caramel-2
cd ~/.local/share/fern/caramel-2
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
```

Then set `tts_engine = "caramel"` (or `/config` in the terminal UI) and restart Fern. `fern --doctor` says whether it's ready. Installed somewhere else, set `caramel_dir`; for the other voice, `caramel_voice = "caramel-2-male"`.

## How Fern uses it

- Fern starts a small helper (`src/voice/caramel_voice.py`, written into the install folder) when speech is turned on. It keeps the model loaded, so it loads once (a few seconds, warming up included); until then, replies are spoken with the system voice.
- Each sentence is sent as Fern writes it, and played as soon as it's far enough ahead to play without a gap, while the next is generated. The first sound comes about half a second after a sentence is written.
- Numbers, times, units, and symbols are written out as words first ("8:30" → "eight thirty", "30m" → "thirty minutes", "61°F" → "sixty-one degrees", "#2" → "number two"): Caramel-2 garbles them.
- A reply that opens with a short, clipped line ("timer set for 30 minutes") is spoken with "okay," in front: without it, Caramel-2 turned the first word into gibberish in listening tests. Longer sentences, and lines that already open with "sure", "got it", and the like, are spoken as written.
- Settings chosen by listening: 7 flow steps (the fast setting; it sounded as good as 16 and keeps up with playback), the default seed (others sometimes added a stray sound after the last word), and a short pause before each sentence (otherwise the first word of a short line came out slurred).
- If the helper can't start or fails, that sentence and the rest are spoken with the system voice. `FERN_CARAMEL_DEBUG=1` prints the helper's timings.

Memory: about 3 GB while loaded, alongside the LLM server. Measured on this machine with Gemma 4 E2B idle, it makes audio at about real time with 7 steps; while the LLM is writing at the same time, somewhat slower.
