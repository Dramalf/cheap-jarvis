# cheap jarvis

A wake-word microphone gate for macOS. It owns your real microphone, listens
for a wake word **locally and fully offline** (openWakeWord — no account, no API
key), and only forwards audio to a **virtual** microphone while the gate is
open. Point Claude / ChatGPT (app or web) at the virtual mic, and background
chatter can never trigger them — only what you say after the wake word gets
through.

```
physical mic ──► [wake word + gate] ──► BlackHole ──► Claude / ChatGPT
```

You don't "intercept" other apps — you **redirect** them. Your script is the
only thing reading the real mic; everything else listens to BlackHole, and you
decide what BlackHole hears.

## One-time setup

1. **Install the virtual audio device** (needs your password; may ask you to
   re-login so macOS loads the driver):
   ```
   brew install blackhole-2ch
   ```

2. Python deps are already installed in `./.venv`. To recreate:
   ```
   python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
   ```
   The small wake-word models (~a few MB) download automatically on first run.

That's it — no signup, no key.

## Run

```
./.venv/bin/python gate.py --list-devices      # confirm BlackHole shows up
./.venv/bin/python gate.py                      # start the gate
```

Then in the target app / browser tab, set the **microphone input to
"BlackHole 2ch"**. Say **"Hey Jarvis"** — the console prints `gate OPEN` and
your following words flow through. After you stop talking, it auto-closes.

> Tip: to also hear yourself / monitor while testing, create a macOS
> **Aggregate Device**, but for a first test just selecting BlackHole as the
> app's input is enough.

## Tuning

| flag | default | meaning |
|------|---------|---------|
| `--model` | `hey_jarvis` | built-in model name, or path to a custom `.onnx`/`.tflite` |
| `--threshold` | `0.5` | wake-word score (0..1) needed to open; raise it if a noisy room false-triggers |
| `--hold` | `8` | seconds the gate stays open after the wake word |
| `--silence-timeout` | `1.5` | close after this much silence |
| `--vad-threshold` | `0.01` | RMS level counted as speech (raise if noisy room) |
| `--input` | default mic | device index or name substring |
| `--output` | `BlackHole` | device index or name substring |
| `--framework` | `onnx` | inference backend (`onnx` or `tflite`) |

Built-in models: `hey_jarvis`, `alexa`, `hey_mycroft`, `hey_rhasspy`, plus
`timer` / `weather`. For a fully custom phrase you can train your own model with
openWakeWord's training notebook and pass the `.onnx` file to `--model`.

## Why openWakeWord

- **100% offline & free** — no account or access key; audio never leaves your Mac.
- Pretrained **"hey jarvis"** model ships ready to use.
- Runs on a tiny CPU footprint via onnxruntime.
