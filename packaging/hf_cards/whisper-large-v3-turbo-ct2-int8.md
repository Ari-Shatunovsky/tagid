---
license: mit
base_model: openai/whisper-large-v3-turbo
pipeline_tag: automatic-speech-recognition
library_name: ctranslate2
tags:
  - ctranslate2
  - faster-whisper
  - whisper
  - int8
language:
  - multilingual
---

# whisper-large-v3-turbo — CTranslate2 int8

[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) converted to
[CTranslate2](https://github.com/OpenNMT/CTranslate2) with int8 weights, for
[faster-whisper](https://github.com/SYSTRAN/faster-whisper).

- 0.8 GB instead of 1.6 GB (fp16); ~1.2 GB VRAM on an NVIDIA GPU with `compute_type="int8_float16"`.
- In our tests on Russian / English / Hebrew dictation the text matched the fp16 model.

```python
from faster_whisper import WhisperModel
model = WhisperModel("<this repo>", device="cuda", compute_type="int8_float16")  # GTX 10xx: "int8"
```

Converted with CTranslate2 4.7.1:

```
ct2-transformers-converter --model openai/whisper-large-v3-turbo --output_dir whisper-large-v3-turbo-ct2-int8 \
    --quantization int8_float16 --copy_files tokenizer.json preprocessor_config.json
```

License: MIT, as the original model (c) OpenAI. Used by a local push-to-talk dictation app for Windows.
