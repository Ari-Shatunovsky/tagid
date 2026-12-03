from faster_whisper import WhisperModel
import logging
import numpy as np

class Transcriber:
    def __init__(self, model_size="small", device="cuda", compute_type="float16", initial_prompt=None):
        logging.info(f"Loading faster-whisper model '{model_size}' on {device} ({compute_type})...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.initial_prompt = initial_prompt
        logging.info("Model loaded successfully.")

    def transcribe(self, audio_data: np.ndarray) -> str:
        """
        Transcribes numpy array audio data.
        faster-whisper expects 16kHz audio data.
        """
        if len(audio_data) == 0:
            return ""

        logging.info("Starting transcription...")
        # beam_size 5 is default, helps with accuracy. Mixed languages work reasonably under auto detection.
        segments, info = self.model.transcribe(audio_data, beam_size=5, initial_prompt=self.initial_prompt)
        
        text_result = []
        for segment in segments:
            text_result.append(segment.text)
            
        full_text = " ".join(text_result).strip()
        logging.info(f"Transcription complete: {full_text}")
        return full_text
