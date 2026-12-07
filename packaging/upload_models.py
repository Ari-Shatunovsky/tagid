r"""Publish the int8 models to your Hugging Face account (public, not gated - downloads need no login).

    venv\Scripts\hf.exe auth login              # once: paste a token with "write" access
    venv\Scripts\python.exe packaging\upload_models.py            # shows what will be uploaded
    venv\Scripts\python.exe packaging\upload_models.py --yes      # uploads
    add --ov for the OpenVINO IR int8 models (Intel GPUs) instead of the CTranslate2 ones

Then set "model_repo_user" in config.json (and in packaging\build.py's package config) to your username.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(r"C:\Programming\Python_utils\models")
NAMES = ["whisper-large-v3-turbo-ct2-int8", "ivrit-whisper-large-v3-turbo-ct2-int8"]
FILES = ["config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"]
OV_NAMES = ["whisper-large-v3-turbo-ov-int8", "ivrit-whisper-large-v3-turbo-ov-int8"]
# what the app downloads (models.OV_FILES) + the files optimum-intel needs to load the folder;
# never the compiled-model cache (.ovcache)
OV_FILES = ["config.json", "generation_config.json", "preprocessor_config.json",
            "openvino_encoder_model.xml", "openvino_encoder_model.bin",
            "openvino_decoder_model.xml", "openvino_decoder_model.bin",
            "openvino_tokenizer.xml", "openvino_tokenizer.bin",
            "openvino_detokenizer.xml", "openvino_detokenizer.bin",
            "openvino_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"]


def main():
    global NAMES, FILES
    ov = "--ov" in sys.argv
    if ov:
        NAMES, FILES = OV_NAMES, OV_FILES
    api = HfApi()
    user = api.whoami()["name"]
    for name in NAMES:
        repo = f"{user}/{name}"
        size = sum((MODELS / name / f).stat().st_size for f in FILES)
        print(f"{repo}: {len(FILES)} files, {size / 2**20:.0f} MB + README.md")
    if "--yes" not in sys.argv:
        print("\nNothing uploaded. Run again with --yes to create the public repos and upload.")
        return
    for name in NAMES:
        repo = f"{user}/{name}"
        api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
        api.upload_file(path_or_fileobj=str(ROOT / "packaging" / "hf_cards" / f"{name}.md"),
                        path_in_repo="README.md", repo_id=repo, commit_message="Model card")
        api.upload_folder(folder_path=str(MODELS / name), repo_id=repo, allow_patterns=FILES,
                          commit_message="OpenVINO IR int8 export" if ov else "CTranslate2 int8 conversion")
        print(f"uploaded: https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
