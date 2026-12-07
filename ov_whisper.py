"""Experimental OpenVINO engine (Intel GPU / NPU / CPU) with the subset of faster-whisper's
WhisperModel API that transcriber.py uses: transcribe(...) and detect_language(...).

Models: OpenVINO IR exported with optimum-intel (``optimum-cli export openvino --weight-format int8``).
Decoding: openvino_genai.WhisperPipeline. Language detection: one decoder step on the
start-of-transcript token over the exported encoder/decoder IR (GenAI does not expose LID probs).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

log = logging.getLogger(__name__)
SR = 16000


class OVWhisperModel:
    def __init__(self, path: str, device: str = "GPU", cache_dir: str | None = None,
                 lid_device: str | None = None, ov_config: dict | None = None):
        """device: GPU / NPU / CPU (or GPU.0 ...). cache_dir: compiled-model cache (default: in the
        model folder). lid_device: where language detection runs (default: device; NPU needs
        static shapes, so pass GPU/CPU there). LID models are compiled on first use."""
        from engine import preload_opencl
        preload_opencl()
        import openvino_genai as ovg

        self.path = Path(path)
        self.device = device
        self.lid_device = lid_device or device
        self.cache_dir = str(cache_dir or (self.path / ".ovcache"))
        self.ov_config = dict(ov_config or {})  # e.g. {"INFERENCE_PRECISION_HINT": "f32"}
        self.pipe = ovg.WhisperPipeline(str(self.path), device, CACHE_DIR=self.cache_dir, **self.ov_config)
        self.gen = self.pipe.get_generation_config()
        self.lang_to_id = dict(self.gen.lang_to_id)  # "<|ru|>" -> token id
        self.sot = int(self.gen.decoder_start_token_id)
        self._enc = self._dec = None
        pp = json.loads((self.path / "preprocessor_config.json").read_text(encoding="utf-8"))
        from ov_mel import FeatureExtractor
        self._fe = FeatureExtractor(feature_size=pp.get("feature_size", 128))

    def _lid_models(self):
        """Encoder + decoder IR compiled separately for one-step language detection."""
        if self._enc is None:
            import openvino as ov
            core = ov.Core()
            core.set_property({"CACHE_DIR": self.cache_dir})
            self._enc = core.compile_model(self.path / "openvino_encoder_model.xml", self.lid_device, self.ov_config)
            self._dec = core.compile_model(self.path / "openvino_decoder_model.xml", self.lid_device, self.ov_config)
        return self._enc, self._dec

    # ------------------------------------------------------------------ API used by transcriber.py
    def transcribe(self, audio, language=None, beam_size=5, initial_prompt=None, hotwords=None,
                   without_timestamps=True, suppress_tokens=None, **_ignored):
        g = self.pipe.get_generation_config()
        g.task = "transcribe"
        g.language = f"<|{language}|>" if language else None
        g.return_timestamps = not without_timestamps
        g.num_beams = max(1, int(beam_size))
        g.initial_prompt = initial_prompt or None
        if hasattr(g, "hotwords"):
            g.hotwords = hotwords or None
        g.max_new_tokens = 440
        if suppress_tokens is not None:
            g.suppress_tokens = list(suppress_tokens)
        res = self.pipe.generate(np.asarray(audio, dtype=np.float32).tolist(), g)
        if res.chunks:
            segs = [SimpleNamespace(text=c.text) for c in res.chunks]
        else:
            segs = [SimpleNamespace(text=t) for t in res.texts]
        return segs, SimpleNamespace(language=language)

    def detect_language(self, audio):
        """-> (lang, prob, [(lang, prob), ...] sorted), like faster-whisper."""
        feats = self._fe(np.asarray(audio, dtype=np.float32)[: SR * 30])
        feats = feats[:, :3000]
        if feats.shape[1] < 3000:
            feats = np.pad(feats, ((0, 0), (0, 3000 - feats.shape[1])))
        enc, _ = self._lid_models()
        hidden = enc({"input_features": feats[None].astype(np.float32)})[0]
        logits = self._decoder_first_step(hidden)
        ids = {k.strip("<|>"): v for k, v in self.lang_to_id.items()}
        sel = np.array([logits[i] for i in ids.values()], dtype=np.float64)
        p = np.exp(sel - sel.max())
        p /= p.sum()
        probs = sorted(zip(ids.keys(), p.tolist()), key=lambda x: -x[1])
        return probs[0][0], probs[0][1], probs

    def _decoder_first_step(self, hidden):
        _, dec = self._lid_models()
        req = dec.create_infer_request()
        feed = {}
        for inp in dec.inputs:
            name = inp.get_any_name()
            if name == "input_ids":
                feed[name] = np.array([[self.sot]], dtype=np.int64)
            elif name == "encoder_hidden_states":
                feed[name] = hidden
            elif name == "beam_idx":
                feed[name] = np.array([0], dtype=np.int32)
            elif name in ("cache_position",):
                feed[name] = np.array([0], dtype=np.int64)
            elif name == "attention_mask":
                feed[name] = np.ones((1, 1), dtype=np.int64)
        out = req.infer(feed)
        return out[dec.output(0)][0, -1]
