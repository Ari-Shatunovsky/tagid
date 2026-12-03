# int8 models + Windows installer (2026-12-02, branch release/int8-installer)

## int8 vs fp16 (live_pause bench, RTX 3080 Laptop)

| | fp16 (app today) | int8_float16 |
|---|---|---|
| VRAM, both models loaded | 4.4 GB | **2.5 GB** |
| model files on disk | 2 x 1.6 GB | **2 x 0.78 GB** |
| load time | 4.8 s | 2.4-3.7 s |
| short clips (17), sum of medians | 1.2 s | 1.4-1.9 s (noise level, most clips 1-200 ms either way) |
| mixed clips (4) | 1.8 s | 0.7-1.1 s |
| long clips (3) | 0.37 s | 0.35 s |
| text | reference | identical on almost all clips; mix_ru_he_en: int8 also caught the Hebrew middle part |

One run put he_tk_d (4 s, starts Russian-sounding) into Russian; fp16 gives ru=0.75 on its first 2.5 s too,
and 4 repeat runs were all correct - a borderline clip, not an int8 regression.
Language probabilities fp16 vs int8 differ by <0.1 on all checked clips.

Models converted with CTranslate2 4.7.1 from the original HF checkpoints
(`--quantization int8_float16 --copy_files tokenizer.json preprocessor_config.json`):
openai/whisper-large-v3-turbo -> `models/whisper-large-v3-turbo-ct2-int8`,
ivrit-ai/whisper-large-v3-turbo -> `models/ivrit-whisper-large-v3-turbo-ct2-int8`.
config.json of both = identical to the fp16 CT2 models in use.

## Package

`venv\Scripts\python.exe packaging\build.py` -> `build\dist\Dictation\` (2.4 GB):
Dictation.exe (supervisor + app, windowed), DictationHotkey.exe (keyboard hook), `_internal\`
(Python, Qt, CTranslate2, cuDNN, cuBLAS 12 from the CUDA Toolkit), `models\` (int8), config/sounds.

`ISCC packaging\installer.iss` -> `build\installer\DictationSetup-0.9.0.exe` (1.94 GB, one file):
per-user install to %LOCALAPPDATA%\Programs\Dictation (no admin), Start menu, optional autostart
(HKCU Run, `--delay 15`), closes the app before upgrade/uninstall, keeps config.json on upgrade.

Tested: clean environment (no CUDA Toolkit on PATH, no HF cache, offline) - models load, hotkey works,
fake-mic dictation RU+HE+EN 17-22 s -> pasted 6-7 ms after release; silent install 41 s,
silent uninstall removes everything. Without an NVIDIA GPU the tray shows a warning instead of crashing.

Not done: icon, code signing (SmartScreen will warn), product name, "Support" link in the tray.

## Distribution for donations (pay what you want)

| channel | role | notes |
|---|---|---|
| GitHub Releases | the download itself | free, unlimited traffic, 2 GiB per file (setup is 1.94 GB - fits) |
| itch.io | store page, "$0 or more", suggested $10-15 | asks for a payment before download but lets you skip; you set itch's cut (can be 0%) |
| Gumroad | alternative store page "$0+" | handles VAT as merchant of record; ~10% + $0.50 per paid sale |
| Ko-fi | donation link in the tray menu and the finish page | 0% on one-off donations (PayPal/Stripe fees only) |
| Boosty | the same for Russian-speaking donors | |

Audience channels: Russian-speaking Israel Telegram chats/FB groups (RU/HE switching is unique),
r/LocalLLaMA, Show HN, Product Hunt - with a 30 s video of a mixed RU/HE dictation.

Before publishing: product name + icon; a "Support" item in the tray menu; decide open source vs not
(open source -> cheap code signing certificates for OSS, e.g. Certum, and more trust for an unsigned exe).
