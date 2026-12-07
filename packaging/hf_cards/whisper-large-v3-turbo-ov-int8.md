---
license: mit
base_model: openai/whisper-large-v3-turbo
pipeline_tag: automatic-speech-recognition
library_name: openvino
tags:
  - openvino
  - openvino-genai
  - whisper
  - int8
language:
  - multilingual
---

# whisper-large-v3-turbo — OpenVINO IR int8

[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) exported to
[OpenVINO](https://github.com/openvinotoolkit/openvino) IR with int8 weights (weight-only compression),
for [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) `WhisperPipeline` on Intel GPUs
(Arc, Core Ultra, Iris Xe). Includes the converted tokenizer and detokenizer.

- 0.8 GB instead of 1.6 GB (fp16).
- In our tests on Russian / English / Hebrew dictation the text matched the CTranslate2 int8 build of the same model.
- On Intel GPUs without XMX matrix engines (Iris Xe, Core Ultra U-series) use greedy decoding
  (`num_beams=1`): beam search with fp16 inference there sometimes loops.

```python
import openvino_genai as ov_genai
pipe = ov_genai.WhisperPipeline("<local copy of this repo>", "GPU")
text = pipe.generate(audio_16khz_float_list, language="<|en|>", task="transcribe").texts[0]
```

Exported with optimum-intel (optimum 2.3.1):

```
optimum-cli export openvino --model openai/whisper-large-v3-turbo --weight-format int8 whisper-large-v3-turbo-ov-int8
```

License: MIT, as the original model (c) OpenAI. Used by a local push-to-talk dictation app for Windows.
