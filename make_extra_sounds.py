"""Placeholder earcons for hands-free lock and cancel (until the ElevenLabs set is made)."""
import wave
import numpy as np

SR = 44100


def tink(freq, ms, vol, attack_ms=6):
    t = np.arange(int(SR * ms / 1000)) / SR
    tone = np.sin(2 * np.pi * freq * t) + 0.08 * np.sin(2 * np.pi * freq * 2 * t)
    env = np.exp(-t * 1000 / ms * 5)
    a = int(SR * attack_ms / 1000)
    env[:a] *= (1 - np.cos(np.linspace(0, np.pi, a))) / 2
    return tone * env * vol


def save(name, x):
    with wave.open(name, "w") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


gap = np.zeros(int(SR * 0.055))
save("sound_lock.wav", np.concatenate([tink(1046.5, 110, 0.22), gap, tink(1568.0, 160, 0.22)]))
save("sound_cancel.wav", np.concatenate([tink(659.3, 110, 0.2), gap, tink(440.0, 170, 0.2)]))
print("ok")
