---
license: apache-2.0
base_model: ivrit-ai/whisper-large-v3-turbo
pipeline_tag: automatic-speech-recognition
library_name: ctranslate2
tags:
  - ctranslate2
  - faster-whisper
  - whisper
  - hebrew
  - int8
language:
  - he
---

# ivrit-ai whisper-large-v3-turbo — CTranslate2 int8

[ivrit-ai/whisper-large-v3-turbo](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo) (Hebrew fine-tune by
[ivrit.ai](https://www.ivrit.ai)) converted to [CTranslate2](https://github.com/OpenNMT/CTranslate2) with int8
weights, for [faster-whisper](https://github.com/SYSTRAN/faster-whisper).

- 0.8 GB instead of 1.6 GB (fp16, [ivrit-ai/whisper-large-v3-turbo-ct2](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2));
  ~1.2 GB VRAM on an NVIDIA GPU with `compute_type="int8_float16"`.
- In our tests on Hebrew dictation the text matched the fp16 CTranslate2 model.
- Language detection of this fine-tune is unreliable (as in the original) - detect the language with a base
  Whisper model and pass `language="he"`.

```python
from faster_whisper import WhisperModel
model = WhisperModel("<this repo>", device="cuda", compute_type="int8_float16")  # GTX 10xx: "int8"
segments, _ = model.transcribe(audio, language="he")
```

Converted with CTranslate2 4.7.1:

```
ct2-transformers-converter --model ivrit-ai/whisper-large-v3-turbo --output_dir ivrit-whisper-large-v3-turbo-ct2-int8 \
    --quantization int8_float16 --copy_files tokenizer.json preprocessor_config.json
```

License: Apache 2.0, as the original model. All credit for the Hebrew training goes to ivrit.ai.
Used by a local push-to-talk dictation app for Windows.
