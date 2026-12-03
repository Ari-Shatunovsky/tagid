import wave
import numpy as np
import os

def create_glass_tink(filename, frequency, duration_ms, volume):
    sample_rate = 44100
    t = np.linspace(0, duration_ms / 1000, int(sample_rate * duration_ms / 1000), False)
    
    # Fundamental + very faint octave + faint perfect fifth
    tone = np.sin(frequency * t * 2 * np.pi) 
    tone += 0.05 * np.sin(frequency * 2 * t * 2 * np.pi) 
    tone += 0.05 * np.sin(frequency * 1.5 * t * 2 * np.pi)
    
    # Envelope: extremely soft attack (40 ms), long exponential release
    attack_samples = int(sample_rate * 0.04) 
    
    envelope = np.zeros_like(t)
    if attack_samples > 0:
        envelope[:attack_samples] = (1 - np.cos(np.linspace(0, np.pi, attack_samples))) / 2
    
    decay_samples = len(t) - attack_samples
    if decay_samples > 0:
        # e^-6 ensures it decays to almost absolute zero smoothly
        envelope[attack_samples:] = np.exp(-np.linspace(0, 6, decay_samples)) 
        
    tone = tone * envelope * volume
    
    audio_data = (tone * 32767).astype(np.int16)
    with wave.open(filename, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(audio_data.tobytes())

# Very quiet and gentle
vol = 0.2 
# Start: A soft chime (A4)
create_glass_tink('sound_start.wav', 440, 600, vol)
# Stop: A soft chime, slightly lower (F4)
create_glass_tink('sound_stop.wav', 349, 600, vol)
# Error: Very low soft sub-thud (A2)
create_glass_tink('sound_error.wav', 110, 800, vol)
# Finished: Delicate high twinkle (E5)
create_glass_tink('sound_finished.wav', 659, 600, vol)
