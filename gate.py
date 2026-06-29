#!/usr/bin/env python3
"""
cheap jarvis — wake-word microphone gate.

Reads the physical microphone, listens for a wake word locally (openWakeWord —
fully offline, no API key), and only forwards audio to a virtual audio device
(BlackHole) while the gate is open. Other apps / web pages select the virtual
device as their microphone, so they only ever hear what you let through.

    physical mic --> [wake word + gate] --> BlackHole --> Claude / ChatGPT

Usage:
    python gate.py --list-devices          # see device indices/names
    python gate.py                         # run with defaults (wake = "hey jarvis")
    python gate.py --model hey_jarvis --threshold 0.5 --hold 8

First run downloads the small openWakeWord models (~a few MB) automatically.
"""

import argparse
import sys
import time

import numpy as np
import sounddevice as sd

RATE = 16000          # openWakeWord works on 16 kHz mono
FRAME = 1280          # 80 ms per chunk — openWakeWord's recommended size
DTYPE = "int16"


def list_devices():
    print(sd.query_devices())
    print("\nDefault input/output:", sd.default.device)


def find_device(name_substr, kind):
    """Find a device index by case-insensitive name substring. kind: 'input'|'output'."""
    want_in = kind == "input"
    for idx, dev in enumerate(sd.query_devices()):
        chans = dev["max_input_channels"] if want_in else dev["max_output_channels"]
        if name_substr.lower() in dev["name"].lower() and chans > 0:
            return idx
    return None


def rms(frame_int16):
    x = frame_int16.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(x * x)) + 1e-9)


def main():
    p = argparse.ArgumentParser(description="cheap jarvis wake-word mic gate (openWakeWord)")
    p.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    p.add_argument("--input", default=None,
                   help="input device index or name substring (default: system default mic)")
    p.add_argument("--output", default="BlackHole",
                   help="output device index or name substring (default: BlackHole)")
    p.add_argument("--model", default="hey_jarvis",
                   help="openWakeWord model name (e.g. hey_jarvis, alexa, hey_mycroft, "
                        "hey_rhasspy) or a path to a custom .onnx/.tflite model")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="0..1 wake-word score needed to open the gate (higher = stricter)")
    p.add_argument("--hold", type=float, default=8.0,
                   help="seconds to keep the gate open after the wake word")
    p.add_argument("--silence-timeout", type=float, default=1.5,
                   help="close the gate after this many seconds of silence")
    p.add_argument("--vad-threshold", type=float, default=0.01,
                   help="RMS level (0..1) above which a frame counts as speech")
    p.add_argument("--framework", default="onnx", choices=["onnx", "tflite"],
                   help="openWakeWord inference backend")
    args = p.parse_args()

    if args.list_devices:
        list_devices()
        return

    # Resolve devices ------------------------------------------------------
    def resolve(val, kind):
        if val is None:
            return None  # use default
        if isinstance(val, str) and val.isdigit():
            return int(val)
        idx = find_device(val, kind)
        if idx is None:
            sys.exit(f"ERROR: no {kind} device matching {val!r}. Run --list-devices.")
        return idx

    in_dev = resolve(args.input, "input")
    out_dev = resolve(args.output, "output")
    if out_dev is None:
        sys.exit("ERROR: BlackHole output device not found. Install it with "
                 "`brew install blackhole-2ch` and run --list-devices.")

    # Wake word engine -----------------------------------------------------
    from openwakeword.model import Model
    try:
        from openwakeword.utils import download_models
        download_models()  # no-op if already cached
    except Exception:
        pass

    if args.model.endswith((".onnx", ".tflite")):
        model = Model(wakeword_models=[args.model], inference_framework=args.framework)
    else:
        model = Model(wakeword_models=[args.model], inference_framework=args.framework)
    model_key = list(model.models.keys())[0]

    out_channels = min(2, sd.query_devices(out_dev)["max_output_channels"])
    silence = np.zeros((FRAME, out_channels), dtype=np.int16)

    in_name = sd.query_devices(in_dev if in_dev is not None else sd.default.device[0])["name"]
    out_name = sd.query_devices(out_dev)["name"]
    print(f"  mic in : {in_name}")
    print(f"  out    : {out_name}  ({out_channels} ch)")
    print(f"  wake   : \"{model_key}\"  threshold={args.threshold}  ({args.framework})")
    print(f"  gate   : hold={args.hold}s  silence-timeout={args.silence_timeout}s")
    print("\nListening… (Ctrl-C to stop)\n")

    in_stream = sd.InputStream(samplerate=RATE, blocksize=FRAME, channels=1,
                               dtype=DTYPE, device=in_dev)
    out_stream = sd.OutputStream(samplerate=RATE, blocksize=FRAME,
                                 channels=out_channels, dtype=DTYPE, device=out_dev)
    in_stream.start()
    out_stream.start()

    gate_open = False
    gate_until = 0.0
    last_voice = 0.0

    try:
        while True:
            pcm, _ = in_stream.read(FRAME)          # (FRAME, 1) int16
            mono = pcm[:, 0]
            now = time.monotonic()

            score = model.predict(mono).get(model_key, 0.0)
            if score >= args.threshold:
                if not gate_open:
                    print(f"[{time.strftime('%H:%M:%S')}] wake word ({score:.2f}) → gate OPEN")
                gate_open = True
                gate_until = now + args.hold
                last_voice = now

            if gate_open:
                if rms(mono) > args.vad_threshold:
                    last_voice = now
                    gate_until = max(gate_until, now + args.silence_timeout)
                if now >= gate_until and (now - last_voice) >= args.silence_timeout:
                    gate_open = False
                    print(f"[{time.strftime('%H:%M:%S')}] gate CLOSED")

            if gate_open:
                if out_channels == 1:
                    out_stream.write(pcm)
                else:
                    out_stream.write(np.repeat(pcm, out_channels, axis=1))
            else:
                out_stream.write(silence)
    except KeyboardInterrupt:
        print("\nstopping.")
    finally:
        in_stream.stop(); in_stream.close()
        out_stream.stop(); out_stream.close()


if __name__ == "__main__":
    main()
