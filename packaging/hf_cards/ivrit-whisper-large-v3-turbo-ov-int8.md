---
license: apache-2.0
base_model: ivrit-ai/whisper-large-v3-turbo
pipeline_tag: automatic-speech-recognition
library_name: openvino
tags:
  - openvino
  - openvino-genai
  - whisper
  - hebrew
  - int8
language:
  - he
---

# ivrit-ai whisper-large-v3-turbo — OpenVINO IR int8

[ivrit-ai/whisper-large-v3-turbo](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo) (Hebrew fine-tune by
[ivrit.ai](https://www.ivrit.ai)) exported to [OpenVINO](https://github.com/openvinotoolkit/openvino) IR with
int8 weights (weight-only compression), for [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai)
`WhisperPipeline` on Intel GPUs (Arc, Core Ultra, Iris Xe). Includes the converted tokenizer and detokenizer.

- 0.8 GB instead of 1.6 GB (fp16).
- In our tests on Hebrew dictation the text matched the CTranslate2 int8 build of the same model.
- Language detection of this fine-tune is unreliable (as in the original) - detect the language with a base
  Whisper model and pass `language="<|he|>"`.
- On Intel GPUs without XMX matrix engines (Iris Xe, Core Ultra U-series) use greedy decoding
  (`num_beams=1`): beam search with fp16 inference there sometimes loops.

```python
import openvino_genai as ov_genai
pipe = ov_genai.WhisperPipeline("<local copy of this repo>", "GPU")
text = pipe.generate(audio_16khz_float_list, language="<|he|>", task="transcribe").texts[0]
```

Exported with optimum-intel (optimum 2.3.1):

```
optimum-cli export openvino --model ivrit-ai/whisper-large-v3-turbo --weight-format int8 ivrit-whisper-large-v3-turbo-ov-int8
```

License: Apache 2.0, as the original model. All credit for the Hebrew training goes to ivrit.ai.
Used by a local push-to-talk dictation app for Windows.
