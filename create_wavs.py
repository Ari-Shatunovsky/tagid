import wave
import numpy as np

def create_wav(filename, frequency, duration_ms, volume):
    sample_rate = 44100
    t = np.linspace(0, duration_ms / 1000, int(sample_rate * duration_ms / 1000), False)
    tone = (np.sin(frequency * t * 2 * np.pi) + 0.5 * np.sin(frequency * 2 * t * 2 * np.pi)) * 0.7 * volume
    fade_len = int(sample_rate * 0.01)
    if fade_len > 0 and len(tone) > fade_len * 2:
        tone[:fade_len] *= np.linspace(0, 1, fade_len)
        tone[-fade_len:] *= np.linspace(1, 0, fade_len)
    audio_data = (tone * 32767).astype(np.int16)
    with wave.open(filename, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(audio_data.tobytes())

create_wav('sound_start.wav', 1000, 150, 0.4)
create_wav('sound_stop.wav', 800, 150, 0.4)
create_wav('sound_error.wav', 400, 500, 0.4)
create_wav('sound_finished.wav', 1200, 100, 0.4)
