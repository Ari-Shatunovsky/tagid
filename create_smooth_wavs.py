import wave
import numpy as np
import os

def create_smooth_wav(filename, frequency, duration_ms, volume):
    sample_rate = 44100
    t = np.linspace(0, duration_ms / 1000, int(sample_rate * duration_ms / 1000), False)
    
    # Pure sine wave is smoother
    tone = np.sin(frequency * t * 2 * np.pi) * volume
    
    # Smooth fade in and out (up to 40ms)
    fade_time = min(0.04, (duration_ms / 1000) / 2.5) 
    fade_len = int(sample_rate * fade_time)
    
    if fade_len > 0:
        # Smooth cosine fade instead of linear fade
        fade_in = (1 - np.cos(np.linspace(0, np.pi, fade_len))) / 2
        fade_out = fade_in[::-1]
        
        tone[:fade_len] *= fade_in
        tone[-fade_len:] *= fade_out

    audio_data = (tone * 32767).astype(np.int16)
    
    with wave.open(filename, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(audio_data.tobytes())

volume = 0.15
create_smooth_wav('sound_start.wav', 600, 200, volume)
create_smooth_wav('sound_stop.wav', 450, 200, volume)
create_smooth_wav('sound_error.wav', 300, 500, volume)
create_smooth_wav('sound_finished.wav', 800, 150, volume)
