from __future__ import annotations

import json
import base64
import io
import time
import tempfile
import traceback
import math
from pathlib import Path
import importlib.util
import shutil
import urllib.request
import threading
import gc
from html import escape

import gradio as gr
from PIL import Image

from modules import shared, script_callbacks
from fap_clipboard import native_image

try:
    from modules.paths import models_path as forge_models_path
except Exception:
    forge_models_path = None


# -----------------------------
# Safe import of taggers_core.py (no sys.path)
# -----------------------------
_CORE_PATH = Path(__file__).resolve().parent / "taggers_core.py"
_spec = importlib.util.spec_from_file_location("tagger_prompt_taggers_core", str(_CORE_PATH))
if _spec is None or _spec.loader is None:
    raise RuntimeError("Failed to create module spec for taggers_core.py")
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)

WD14Tagger = _core.WD14Tagger
WDSwinV2V3Tagger = _core.WDSwinV2V3Tagger
WDViTV3Tagger = _core.WDViTV3Tagger
WDEVAV3Tagger = _core.WDEVAV3Tagger
WDConvV3Tagger = _core.WDConvV3Tagger
DeepDanbooruTagger = _core.DeepDanbooruTagger
E621Tagger = _core.E621Tagger
MODERN_MODELS = _core.MODERN_MODELS
_TAGGER_LOCK = threading.RLock()


# -----------------------------
# Settings
# -----------------------------
def _norm_dir(p: str) -> str:
    return (p or "").strip().strip('"').strip("'")


def _get_models_dir() -> str:
    try:
        return _norm_dir(shared.opts.data.get("tagger_prompt_models_dir", "") or "")
    except Exception:
        return ""


def _get_default_negative_words() -> str:
    try:
        value = shared.opts.data.get("tagger_prompt_default_negative_words", _DEFAULT_NEGATIVE_WORDS) or ""
    except Exception:
        value = _DEFAULT_NEGATIVE_WORDS
    return str(value)


_MODEL_DOWNLOADS = {
    "wd14": {
        "folder": "wd14",
        "files": {
            "model.onnx": "https://huggingface.co/SmilingWolf/wd-v1-4-convnext-tagger-v2/resolve/main/model.onnx?download=true",
            "selected_tags.csv": "https://huggingface.co/SmilingWolf/wd-v1-4-convnext-tagger-v2/resolve/main/selected_tags.csv?download=true",
        },
    },
    "wd3": {
        "folder": "wd_swinv2_v3",
        "files": {
            "model.onnx": "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/model.onnx?download=true",
            "selected_tags.csv": "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/selected_tags.csv?download=true",
        },
    },
    "wd_vit_v3": {
        "folder": "wd_vit_v3",
        "files": {
            "model.onnx": "https://huggingface.co/SmilingWolf/wd-vit-tagger-v3/resolve/main/model.onnx?download=true",
            "selected_tags.csv": "https://huggingface.co/SmilingWolf/wd-vit-tagger-v3/resolve/main/selected_tags.csv?download=true",
        },
    },
    "wd_eva_v3": {
        "folder": "wd_eva_v3",
        "files": {
            "model.onnx": "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/resolve/main/model.onnx?download=true",
            "selected_tags.csv": "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/resolve/main/selected_tags.csv?download=true",
        },
    },
    "wd_conv_v3": {
        "folder": "wd_conv_v3",
        "files": {
            "model.onnx": "https://huggingface.co/SmilingWolf/wd-convnext-tagger-v3/resolve/main/model.onnx?download=true",
            "selected_tags.csv": "https://huggingface.co/SmilingWolf/wd-convnext-tagger-v3/resolve/main/selected_tags.csv?download=true",
        },
    },
    "ddb": {
        "folder": "deepdanbooru",
        "files": {
            "model.onnx": "https://huggingface.co/chinoll/deepdanbooru/resolve/main/deepdanbooru.onnx?download=true",
            "tags.txt": "https://huggingface.co/chinoll/deepdanbooru/resolve/main/tags.txt?download=true",
        },
    },
    "e621": {
        "folder": "e621",
        "files": {
            "model.onnx": "https://huggingface.co/silveroxides/Z3D-E621-Convnext/resolve/main/model.onnx?download=true",
            "selected_tags.csv": "https://huggingface.co/silveroxides/Z3D-E621-Convnext/resolve/main/selected_tags.csv?download=true",
        },
    },
}


# New models use the same directory setting, separate folders, and lazy downloads.
for _key, _model in MODERN_MODELS.items():
    _MODEL_DOWNLOADS[_key] = {
        "folder": _key,
        "files": {remote: f"https://huggingface.co/{_model['repo']}/resolve/main/{remote}?download=true"
                  for remote in _model["files"]},
    }

_DEFAULT_NEGATIVE_WORDS = "logo, watermark, patreon logo, patreon username, artist name, web address"
_PROMPT_EXPANSION_FOLDER = "prompt_expansion/fooocus_expansion"
_PROMPT_EXPANSION_FILES = {
    "config.json": "https://raw.githubusercontent.com/lllyasviel/Fooocus/main/models/prompt_expansion/fooocus_expansion/config.json",
    "merges.txt": "https://raw.githubusercontent.com/lllyasviel/Fooocus/main/models/prompt_expansion/fooocus_expansion/merges.txt",
    "special_tokens_map.json": "https://raw.githubusercontent.com/lllyasviel/Fooocus/main/models/prompt_expansion/fooocus_expansion/special_tokens_map.json",
    "tokenizer_config.json": "https://raw.githubusercontent.com/lllyasviel/Fooocus/main/models/prompt_expansion/fooocus_expansion/tokenizer_config.json",
    "vocab.json": "https://raw.githubusercontent.com/lllyasviel/Fooocus/main/models/prompt_expansion/fooocus_expansion/vocab.json",
    "positive.txt": "https://raw.githubusercontent.com/lllyasviel/Fooocus/main/models/prompt_expansion/fooocus_expansion/positive.txt",
    "pytorch_model.bin": "https://huggingface.co/lllyasviel/misc/resolve/main/fooocus_expansion.bin",
}
_NEG_INF = -8192.0
_SEED_LIMIT_NUMPY = 2**32
_prompt_enhancer_singleton = None


def on_ui_settings():
    shared.opts.add_option(
        "tagger_prompt_models_dir",
        shared.OptionInfo(
            "",
            "Tagger models directory (legacy + modern taggers)",
            section=("tagger_prompt", "Tagger Prompt"),
        ),
    )
    shared.opts.add_option(
        "tagger_prompt_default_negative_words",
        shared.OptionInfo(
            _DEFAULT_NEGATIVE_WORDS,
            "Default Negative Words",
            section=("tagger_prompt", "Tagger Prompt"),
        ),
    )


script_callbacks.on_ui_settings(on_ui_settings)


# -----------------------------
# Helpers
# -----------------------------
def _now_ms() -> int:
    return int(time.time() * 1000)


def _default_models_dir() -> Path:
    if forge_models_path:
        return Path(forge_models_path) / "ai_prompt"
    return Path.cwd() / "models" / "ai_prompt"


def _resolve_models_dir() -> tuple[str, bool]:
    configured_dir = _get_models_dir()
    if configured_dir:
        return configured_dir, False
    return str(_default_models_dir()), True


def _download_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_suffix(dst.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    print(f"[Tagger Prompt] Downloading {dst.name} to {dst.parent}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, tmp_path.open("wb") as f:
            shutil.copyfileobj(resp, f, length=1024 * 1024)
            expected = resp.headers.get("Content-Length")
        if expected and tmp_path.stat().st_size != int(expected):
            raise IOError(f"Incomplete download: {dst.name}")
        if tmp_path.stat().st_size == 0:
            raise IOError(f"Empty download: {dst.name}")
        tmp_path.replace(dst)
        print(f"[Tagger Prompt] Downloaded {dst.name}", flush=True)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


class _CLSetupRequired(RuntimeError):
    """CL files must be obtained from the author's gated repository."""


def _cl_setup_guide(tagger_key: str, models_dir: str) -> str:
    if tagger_key != "cl_v201a":
        return ""
    spec = _MODEL_DOWNLOADS[tagger_key]
    model_dir = Path(models_dir) / spec["folder"]
    missing = [name for name in spec["files"]
               if not (model_dir / name).is_file()]
    if not missing:
        return ""
    folder = escape(str((model_dir / "v2_01a").absolute()))
    repo = MODERN_MODELS[tagger_key]["repo"]
    url = f"https://huggingface.co/{repo}"
    links = []
    for name in spec["files"]:
        state = " (missing)" if name in missing else " (installed)"
        links.append(f'<li><a href="{url}/blob/main/{name}" target="_blank" '
                     f'rel="noopener noreferrer">{Path(name).name}</a>{state}</li>')
    return (
        '<div style="padding:10px 12px;border:1px solid var(--border-color-primary, #888);'
        'border-radius:8px;line-height:1.55">'
        '<strong>CL v2.01a — Manual installation</strong>'
        f'<p>1. <a href="{url}/tree/main/v2_01a" target="_blank" '
        'rel="noopener noreferrer">Open the official Hugging Face model page</a>. '
        'Sign in and accept the model terms.</p>'
        '<p>2. Download these three files (keep their original names):</p>'
        f'<ul>{"".join(links)}</ul>'
        '<p>3. Create this folder if needed and place all three files in it:</p>'
        f'<div style="overflow-wrap:anywhere;user-select:all"><code>{folder}</code></div>'
        '<p>4. Click CL v2.01a again, then Generate Tags. No Forge restart is needed.</p></div>'
    )


def _cl_guide_update(tagger_key: str, models_dir: str | None = None):
    if models_dir is None:
        models_dir, _ = _resolve_models_dir()
    guide = _cl_setup_guide(tagger_key, models_dir)
    return gr.update(value=guide, visible=bool(guide))


def _ensure_model_available(tagger_key: str, models_dir: str, files=None):
    spec = _MODEL_DOWNLOADS.get(tagger_key)
    if spec is None:
        raise ValueError(f"Unknown tagger: {tagger_key}")

    model_dir = Path(models_dir) / spec["folder"]
    names = spec["files"] if files is None else files
    missing = [name for name in names if not (model_dir / name).is_file()]
    if not missing:
        return

    if tagger_key == "cl_v201a":
        raise _CLSetupRequired("CL v2.01a requires manual installation. Select the model to view instructions.")

    for name in missing:
        url = spec["files"].get(name)
        if url is None and tagger_key == "pixai_v1" and name == "model.onnx":
            url = f"https://huggingface.co/{MODERN_MODELS[tagger_key]['repo']}/resolve/main/model.onnx?download=true"
        if url is None:
            raise ValueError(f"Unknown model asset: {name}")
        _download_file(url, model_dir / name)


def _safe_str(x) -> str:
    x = str(x)
    for _ in range(16):
        x = x.replace("  ", " ")
    return x.strip(",. \r\n")


def _ensure_prompt_expansion_assets(models_dir: str) -> tuple[Path, list[str]]:
    root = Path(models_dir) / _PROMPT_EXPANSION_FOLDER
    missing = [name for name in _PROMPT_EXPANSION_FILES if not (root / name).exists()]
    if not missing:
        return root, []

    downloaded: list[str] = []
    print(f"[Fooocus V2] Missing assets: {len(missing)}. Downloading to: {root}")
    for name in missing:
        print(f"[Fooocus V2] Downloading: {name}")
        _download_file(_PROMPT_EXPANSION_FILES[name], root / name)
        downloaded.append(name)
        print(f"[Fooocus V2] Downloaded: {name}")
    print("[Fooocus V2] Asset download complete.")
    return root, downloaded


class _FooocusPromptEnhancer:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.model = None
        self.tokenizer = None
        self.logits_bias = None
        self._loaded = False

    def ensure_loaded(self):
        if self._loaded:
            return

        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForCausalLM.from_pretrained(str(self.model_dir))
        self.model.eval()

        if torch.cuda.is_available():
            self.model = self.model.to("cuda")

        positive_words = (self.model_dir / "positive.txt").read_text(encoding="utf-8").splitlines()
        positive_words = {"Ġ" + w.lower() for w in positive_words if w}

        logits_bias = torch.zeros((1, len(self.tokenizer.vocab)), dtype=torch.float32) + _NEG_INF
        for token, token_id in self.tokenizer.vocab.items():
            if token in positive_words:
                logits_bias[0, token_id] = 0

        self.logits_bias = logits_bias
        self._loaded = True

    def _logits_processor(self, input_ids, scores):
        import torch

        bias = self.logits_bias.to(scores).clone()
        bias[0, input_ids[0].to(bias.device).long()] = _NEG_INF
        # Allow comma token, same as Fooocus expansion.py
        bias[0, 11] = 0
        return scores + bias

    def expand(self, prompt: str, seed: int) -> str:
        self.ensure_loaded()

        import torch
        from transformers import set_seed
        from transformers.generation.logits_process import LogitsProcessorList

        prompt = _safe_str(prompt)
        if not prompt:
            return ""

        seed = int(seed) % _SEED_LIMIT_NUMPY
        set_seed(seed)
        prompt = prompt + ","

        tokenized = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        tokenized.data["input_ids"] = tokenized.data["input_ids"].to(device)
        tokenized.data["attention_mask"] = tokenized.data["attention_mask"].to(device)

        current_token_length = int(tokenized.data["input_ids"].shape[1])
        max_token_length = 75 * int(math.ceil(float(current_token_length) / 75.0))
        max_new_tokens = max_token_length - current_token_length
        if max_new_tokens <= 0:
            return prompt[:-1]

        with torch.no_grad():
            features = self.model.generate(
                **tokenized,
                top_k=100,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                logits_processor=LogitsProcessorList([self._logits_processor]),
            )
        decoded = self.tokenizer.batch_decode(features, skip_special_tokens=True)
        return _safe_str(decoded[0])


def _get_prompt_enhancer(models_dir: str) -> _FooocusPromptEnhancer:
    global _prompt_enhancer_singleton

    model_dir, _ = _ensure_prompt_expansion_assets(models_dir)
    if _prompt_enhancer_singleton is None:
        _prompt_enhancer_singleton = _FooocusPromptEnhancer(model_dir)
    return _prompt_enhancer_singleton


def _maybe_enhance_prompt(prompt_text: str, models_dir: str) -> str:
    prompt_text = _safe_str(prompt_text)
    if not prompt_text:
        return ""

    enhancer = _get_prompt_enhancer(models_dir)
    seed = _now_ms()
    return enhancer.expand(prompt_text, seed=seed)


def _sync_negative_words_in_ui_config(default_negative_words: str):
    try:
        cfg_path = getattr(getattr(shared, "cmd_opts", None), "ui_config_file", None)
        if not cfg_path:
            return
        cfg_file = Path(cfg_path)
        if not cfg_file.exists():
            return

        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return

        changed = False
        for tab in ("txt2img", "img2img"):
            key = f"{tab}/Negative words/value"
            if data.get(key) != default_negative_words:
                data[key] = default_negative_words
                changed = True

        if changed:
            cfg_file.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")
    except Exception:
        pass


def _build_tagger(tagger_key: str, models_dir: str):
    if not models_dir:
        raise RuntimeError("Models directory is not set. Go to Settings → Tagger Prompt and set it.")

    if tagger_key in MODERN_MODELS:
        return _core.ModernTagger(models_dir, tagger_key)
    if tagger_key == "wd14":
        return WD14Tagger(models_dir)
    if tagger_key == "wd3":
        return WDSwinV2V3Tagger(models_dir)
    if tagger_key == "wd_vit_v3":
        return WDViTV3Tagger(models_dir)
    if tagger_key == "wd_eva_v3":
        return WDEVAV3Tagger(models_dir)
    if tagger_key == "wd_conv_v3":
        return WDConvV3Tagger(models_dir)
    if tagger_key == "ddb":
        return DeepDanbooruTagger(models_dir)
    if tagger_key == "e621":
        return E621Tagger(models_dir)

    raise ValueError(f"Unknown tagger: {tagger_key}")


def _save_pil_to_temp(pil_img: Image.Image) -> str:
    tmp_dir = Path(tempfile.gettempdir()) / "forge_tagger_prompt"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_dir / f"tagger_prompt_{_now_ms()}.jpg"
    pil_img.save(path, format="JPEG", quality=95)
    return str(path)


def _parse_negative_words(negative_words: str) -> set[str]:
    return {
        " ".join(word.strip().lower().split())
        for word in (negative_words or "").split(",")
        if word.strip()
    }


def _filter_tags_text(tags_text: str, negative_words: str) -> str:
    blocked = _parse_negative_words(negative_words)
    if not blocked:
        return tags_text or ""

    tags = [tag.strip() for tag in (tags_text or "").split(",")]
    filtered = []
    for tag in tags:
        if not tag:
            continue
        normalized = " ".join(tag.lower().split())
        if normalized in blocked:
            continue
        filtered.append(tag)
    return ", ".join(filtered)


def _split_tags_csv(text: str) -> list[str]:
    return [tag.strip() for tag in (text or "").split(",") if tag.strip()]


def _normalize_tag_for_compare(tag: str) -> str:
    return " ".join((tag or "").lower().split())


def _apply_enhancement_strength(original_text: str, enhanced_text: str, strength: float) -> str:
    original_tags = _split_tags_csv(original_text)
    enhanced_tags = _split_tags_csv(enhanced_text)

    if not enhanced_tags:
        return ", ".join(original_tags)

    strength = max(0.0, min(1.0, float(strength)))
    if strength <= 0.0:
        return ", ".join(original_tags)
    if strength >= 1.0:
        return ", ".join(enhanced_tags)

    original_norm = {_normalize_tag_for_compare(t) for t in original_tags}
    extras = [t for t in enhanced_tags if _normalize_tag_for_compare(t) not in original_norm]
    if not extras:
        return ", ".join(original_tags)

    keep_count = int(round(len(extras) * strength))
    if keep_count <= 0:
        return ", ".join(original_tags)

    merged = original_tags + extras[:keep_count]
    return ", ".join(merged)



def _available_ram():
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("Cannot verify available RAM: psutil is missing. No packages were changed.") from exc
    return psutil.virtual_memory().available


def _unload_generation_model():
    # Use Forge's public unload action. It resets the checkpoint hash and calls
    # the CURRENT backend manager, including Dynamic VRAM's installed hooks.
    # Do not touch individual VBAR pages, model references or private pools.
    from modules import sd_models
    from backend import memory_management
    unload = getattr(sd_models, "unload_model_weights", None)
    empty_cache = getattr(memory_management, "soft_empty_cache", None)
    if not callable(unload) or not callable(empty_cache):
        raise RuntimeError("Forge's supported unload/cache API is unavailable. Unload the generation model manually.")
    unload()
    gc.collect()
    empty_cache()


def _make_memory_guard():
    # One unload attempt per request, including a possible PixAI CPU fallback.
    # All calls happen under Forge's generation queue lock.
    attempted = False

    def require(min_gib, label):
        nonlocal attempted
        floor = min_gib * 1024**3
        available = _available_ram()
        if available >= floor:
            return
        if not attempted:
            attempted = True
            print(f"[Tagger Prompt] {label}: {available/1024**3:.2f} GiB available; "
                  f"need {min_gib} GiB. Unloading generation model...", flush=True)
            try:
                _unload_generation_model()
            except Exception as exc:
                raise RuntimeError(f"{label}: automatic model unload failed: {exc}. "
                                   "Tagging cancelled; no packages were changed.") from exc
            available = _available_ram()
            # Give Windows a bounded opportunity to reclaim released pages.
            for _ in range(4):
                if available >= floor:
                    break
                time.sleep(0.25)
                available = _available_ram()
            print(f"[Tagger Prompt] RAM after unload: {available/1024**3:.2f} GiB available.", flush=True)
            if available >= floor:
                print(f"[Tagger Prompt] {label}: continuing tagger startup.", flush=True)
                return
        raise RuntimeError(f"{label} needs {min_gib} GiB available RAM; "
                           f"only {available/1024**3:.2f} GiB available after unload. "
                           "Close other applications. No packages were changed.")

    return require


def _run_tagger_on_pil(tagger_key, pil_img, gen_th, char_th, negative_words):
    # Serialise tagger loads across txt2img and img2img.
    with _TAGGER_LOCK:
        if tagger_key not in MODERN_MODELS:
            return _run_legacy_tagger_on_pil(tagger_key, pil_img, gen_th, char_th, negative_words)
        # Never unload generation weights while a normal Forge generation runs.
        try:
            from modules.call_queue import queue_lock
        except ImportError as exc:
            raise RuntimeError("Forge generation queue unavailable; modern tagging cancelled for safety.") from exc
        with queue_lock:
            return _run_modern_tagger(tagger_key, pil_img, gen_th, char_th, negative_words)


def _run_modern_tagger(tagger_key, pil_img, gen_th, char_th, negative_words):
    models_dir, _ = _resolve_models_dir()
    if tagger_key == "cl_v201a":
        _ensure_model_available(tagger_key, models_dir)
    guard = _make_memory_guard()
    label = MODERN_MODELS[tagger_key]["label"]
    guard(5, label)
    if tagger_key not in ("pixai_v1", "cl_v201a"):
        _ensure_model_available(tagger_key, models_dir)
        guard(5, label)  # available RAM may change during downloads
    tagger = _build_tagger(tagger_key, models_dir)
    tagger.memory_guard = guard
    if tagger_key == "pixai_v1":
        tagger.ensure_assets = lambda names: _ensure_model_available(tagger_key, models_dir, names)
    try:
        tags = tagger.predict(pil_img, float(gen_th), True, float(char_th))
        return _filter_tags_text(", ".join(tags), negative_words)
    finally:
        tagger.close()


def _run_legacy_tagger_on_pil(
    tagger_key: str, pil_img: Image.Image, gen_th: float, char_th: float, negative_words: str
) -> str:
    models_dir, should_autodownload = _resolve_models_dir()
    if should_autodownload:
        _ensure_model_available(tagger_key, models_dir)
    tagger = _build_tagger(tagger_key, models_dir)

    if hasattr(tagger, "ensure_loaded"):
        tagger.ensure_loaded()

    if not hasattr(tagger, "predict"):
        raise RuntimeError("Tagger object has no predict() method.")

    img_path = _save_pil_to_temp(pil_img)

    # WD-style taggers / E621 support both general + character thresholds.
    # DeepDanbooru uses only general threshold.
    if tagger_key == "ddb":
        out = tagger.predict(img_path, float(gen_th))
    else:
        use_char = True
        out = tagger.predict(img_path, float(gen_th), use_char, float(char_th))

    if out is None:
        return ""
    if isinstance(out, str):
        return _filter_tags_text(out.strip(), negative_words)
    if isinstance(out, (list, tuple)):
        tags_text = ", ".join([str(x).strip() for x in out if str(x).strip()])
        return _filter_tags_text(tags_text, negative_words)
    if isinstance(out, dict):
        try:
            items = sorted(out.items(), key=lambda kv: float(kv[1]), reverse=True)
            tags_text = ", ".join([str(k).strip() for k, _ in items if str(k).strip()])
            return _filter_tags_text(tags_text, negative_words)
        except Exception:
            tags_text = ", ".join([str(k).strip() for k in out.keys() if str(k).strip()])
            return _filter_tags_text(tags_text, negative_words)
    return _filter_tags_text(str(out).strip(), negative_words)


# -----------------------------
# Script
# -----------------------------
def build_tagger_ui(is_img2img):
    default_negative_words = _get_default_negative_words()
    _sync_negative_words_in_ui_config(default_negative_words)

    # unique suffix per tab to avoid ID collisions in DOM
    ui_suffix = "i2i" if is_img2img else "t2i"

    # ids
    eid_tagger_row = f"tp_tagger_row_{ui_suffix}"
    eid_modern_row = f"tp_modern_row_{ui_suffix}"
    eid_content = f"tp_content_{ui_suffix}"
    eid_main_layout = f"tp_main_layout_{ui_suffix}"
    eid_controls_col = f"tp_controls_col_{ui_suffix}"
    eid_image_col = f"tp_image_col_{ui_suffix}"
    eid_sliders_row = f"tp_sliders_row_{ui_suffix}"
    eid_enhance_row = f"tp_enhance_row_{ui_suffix}"
    eid_image = f"tp_image_{ui_suffix}"
    eid_status = f"tp_status_{ui_suffix}"
    eid_actions = f"tp_actions_{ui_suffix}"

    selected_tagger = gr.State("wd14")
    threshold_state = gr.State({})

    with gr.Accordion("Tagger Prompt", open=False):
        gr.HTML(
            f"""
<style>
  #{eid_tagger_row}, #{eid_modern_row}, #{eid_actions}{{
display:flex !important;
flex-wrap:wrap !important;
justify-content:flex-start !important;
align-items:center !important;
gap:4px !important;
  }}
  #{eid_tagger_row} > *, #{eid_modern_row} > *,
  #{eid_actions} > *{{
flex:0 0 auto !important;
min-width:0 !important;
width:auto !important;
max-width:100% !important;
  }}
  #{eid_tagger_row} button, #{eid_modern_row} button,
  #{eid_actions} button,
  #{eid_tagger_row} button.gr-button, #{eid_modern_row} button.gr-button{{
height:auto !important;
width:auto !important;
min-width:0 !important;
white-space:nowrap !important;
border-radius:5px !important;
  }}

  /* Forge variants do not agree on the default spacing of Accordion children.
 Keep this panel self-contained, so it has the same comfortable gutters
 whether it is displayed directly or inside a tabs-extension container. */
  #{eid_content}{{
box-sizing:border-box !important;
width:100% !important;
margin:0 !important;
padding:10px !important;
gap:8px !important;
background:var(--block-background-fill) !important;
border-radius:8px !important;
  }}
  #{eid_content} > .gradio-container{{margin:0 !important;}}

  #{eid_main_layout}{{
display:grid !important;
grid-template-columns:minmax(0, 1fr) minmax(0, 1fr);
gap:12px;
align-items:start;
  }}
  #{eid_main_layout} > *{{min-width:0 !important;}}
  #{eid_controls_col}, #{eid_image_col}{{
min-width:0 !important;
gap:8px !important;
  }}

  #{eid_status} {{ min-height: 1.2em; }}

  #{eid_sliders_row} {{ margin-top: 6px; }}

  @media (max-width: 900px){{
#{eid_main_layout}{{grid-template-columns:1fr;}}
  }}
</style>

"""
        )

        with gr.Column(elem_id=eid_content):
            with gr.Row(elem_id=eid_tagger_row):
                btn_wd14 = gr.Button("WD14", variant="primary", scale=0, min_width=0)
                btn_wd3 = gr.Button("WD3", variant="secondary", scale=0, min_width=0)
                btn_wd_vit_v3 = gr.Button("WD ViT v3", variant="secondary", scale=0, min_width=0)
                btn_wd_eva_v3 = gr.Button("WD EVA v3", variant="secondary", scale=0, min_width=0)
                btn_wd_conv_v3 = gr.Button("WD Conv v3", variant="secondary", scale=0, min_width=0)
                btn_ddb = gr.Button("DDB", variant="secondary", scale=0, min_width=0)
                btn_e621 = gr.Button("E621", variant="secondary", scale=0, min_width=0)

            # A separate row: original seven buttons retain their order.
            with gr.Row(elem_id=eid_modern_row):
                modern_buttons = {
                    key: gr.Button(spec["label"], variant="secondary", scale=0, min_width=0)
                    for key, spec in MODERN_MODELS.items()
                }
            tagger_buttons = {
                "wd14": btn_wd14, "wd3": btn_wd3, "wd_vit_v3": btn_wd_vit_v3,
                "wd_eva_v3": btn_wd_eva_v3, "wd_conv_v3": btn_wd_conv_v3,
                "ddb": btn_ddb, "e621": btn_e621,
                **modern_buttons,
            }

            model_setup_guide = gr.HTML("", visible=False)

            with gr.Row(elem_id=eid_main_layout):
                with gr.Column(elem_id=eid_controls_col, scale=1):
                    # Threshold sliders (no custom styles)
                    with gr.Row(elem_id=eid_sliders_row):
                        gen_slider = gr.Slider(0.0, 1.0, step=0.01, value=0.35, label="Gen")
                        char_slider = gr.Slider(0.0, 1.0, step=0.01, value=0.90, label="Char")
                    with gr.Row(elem_id=eid_enhance_row):
                        prompt_enhance_enabled = gr.Checkbox(
                            label="Fooocus V2 Prompt Enhancement",
                            value=False,
                            scale=1,
                        )
                        enhance_strength = gr.Slider(
                            0.0,
                            1.0,
                            step=0.05,
                            value=1.0,
                            label="Strength",
                            scale=1,
                        )
                    negative_words = gr.Textbox(
                        label="Negative words",
                        lines=2,
                        value=default_negative_words,
                        placeholder="Comma-separated words/phrases to exclude from tags",
                    )

                    with gr.Row(elem_id=eid_actions):
                        generate_btn = gr.Button("Generate Tags", variant="primary", scale=0, min_width=0)
                        send_btn = gr.Button("Insert into Prompt", scale=0, min_width=0)
                        paste_btn = gr.Button("Past", scale=0, min_width=0)
                    paste_payload = gr.Textbox(value="", visible=False)
                    status = gr.Markdown("Upload or paste an image, then click Generate Tags.", elem_id=eid_status)

                with gr.Column(elem_id=eid_image_col, scale=1):
                    image_input = gr.Image(
                        label="Image",
                        type="pil",
                        sources=["upload"],
                        height=260,
                        elem_id=eid_image,
                        interactive=True,
                    )

            out_tags = gr.Textbox(label="Tags / Prompt", lines=4)

        # Insert ONLY into active tab prompt + scroll to that prompt
        js_replace_prompt_and_scroll = r"""
            (tags) => {
                const val = (tags ?? "").toString();
                const t2i = document.querySelector('#txt2img_prompt textarea');
                const i2i = document.querySelector('#img2img_prompt textarea');

                const isVisible = (el) => {
                  if (!el) return false;
                  const r = el.getClientRects();
                  if (!r || r.length === 0) return false;
                  const cs = window.getComputedStyle(el);
                  if (!cs) return false;
                  if (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0') return false;
                  let p = el;
                  while (p) {
                    if (p === document.body) break;
                    const ps = window.getComputedStyle(p);
                    if (ps && ps.display === 'none') return false;
                    p = p.parentElement;
                  }
                  return true;
                };

                const ae = document.activeElement;
                const focusedIsT2i = (t2i && (ae === t2i || (ae && ae.closest && ae.closest('#txt2img_prompt'))));
                const focusedIsI2i = (i2i && (ae === i2i || (ae && ae.closest && ae.closest('#img2img_prompt'))));

                const tabIsVisible = (id) => {
                  const el = document.querySelector(id);
                  return isVisible(el);
                };

                let target = null;
                if (focusedIsT2i) target = t2i;
                else if (focusedIsI2i) target = i2i;
                else if (typeof get_uiCurrentTabContent === 'function') {
                  try {
                    const currentTab = get_uiCurrentTabContent();
                    if (currentTab && currentTab.id === 'tab_img2img') target = i2i;
                    else if (currentTab && currentTab.id === 'tab_txt2img') target = t2i;
                  } catch(e) {}
                }
                if (!target && typeof activePromptTextarea === 'object') {
                  try {
                    if (activePromptTextarea.img2img === i2i) target = i2i;
                    else if (activePromptTextarea.txt2img === t2i) target = t2i;
                  } catch(e) {}
                }
                if (!target) {
                  if (tabIsVisible('#tab_img2img')) target = i2i;
                  else if (tabIsVisible('#tab_txt2img')) target = t2i;
                  else if (isVisible(t2i)) target = t2i;
                  else if (isVisible(i2i)) target = i2i;
                  else target = t2i || i2i;
                }

                if (!target) return "Could not find the active Prompt field.";

                target.value = val;
                if (typeof updateInput === 'function') {
                  try { updateInput(target); } catch(e) {
                    target.dispatchEvent(new Event('input', { bubbles: true }));
                  }
                } else {
                  target.dispatchEvent(new Event('input', { bubbles: true }));
                }
                target.dispatchEvent(new Event('change', { bubbles: true }));

                const isImg2Img = target === i2i;
                const promptBlock = target.closest('#txt2img_prompt, #img2img_prompt') || target;
                const phystonBlock = document.querySelector(isImg2Img ? '#phystonPrompt_img2img_prompt' : '#phystonPrompt_txt2img_prompt');
                const scrollTarget = isVisible(promptBlock) ? promptBlock : (isVisible(phystonBlock) ? phystonBlock : null);
                try {
                  if (scrollTarget) scrollTarget.scrollIntoView({ behavior: 'smooth', block: 'center' });
                  else window.scrollTo({ top: 0, behavior: 'smooth' });
                } catch(e){
                  try { window.scrollTo({ top: 0, behavior: 'smooth' }); } catch(e2){}
                }
                if (isVisible(target)) {
                  setTimeout(() => {
                    try { target.focus({ preventScroll: true }); } catch(e){}
                  }, 700);
                }
                return "";
            }
        """

        def generate_tags(pil_img, tagger_key, gen_th, char_th, negative_words_text, enhance_prompt, enhance_strength_value):
            models_dir, _ = _resolve_models_dir()
            guide_html = _cl_setup_guide(tagger_key, models_dir)
            guide = gr.update(value=guide_html, visible=bool(guide_html))
            if guide_html:
                return gr.update(), "CL v2.01a requires manual installation.", guide
            if pil_img is None:
                return gr.update(), "Upload or paste an image first.", guide
            try:
                tags = _run_tagger_on_pil(
                    tagger_key,
                    pil_img,
                    float(gen_th),
                    float(char_th),
                    negative_words_text,
                )
                if enhance_prompt:
                    try:
                        _, downloaded_files = _ensure_prompt_expansion_assets(models_dir)
                        enhanced = _maybe_enhance_prompt(tags, models_dir)
                        tags = _apply_enhancement_strength(tags, enhanced, float(enhance_strength_value))
                        if downloaded_files:
                            return tags, f"Done. Fooocus V2 downloaded {len(downloaded_files)} file(s).", guide
                        return tags, "Done. Fooocus V2 model cache is ready.", guide
                    except Exception as e:
                        return tags, f"Tags done. Prompt enhancement skipped: {e}", guide
                return tags, "Done.", guide
            except _CLSetupRequired:
                return gr.update(), "CL v2.01a requires manual installation.", _cl_guide_update(tagger_key)
            except Exception as e:
                tb = traceback.format_exc()
                print(f"[Tagger Prompt] {tb}", flush=True)
                if hasattr(gr, "Warning"):
                    gr.Warning(f"Tagger error: {e}")
                return gr.update(), f"Tagger error: {e}", guide

        def select_tagger(key, previous_key, gen_value, char_value, saved):
            variants = tuple(gr.update(variant="primary" if key == k else "secondary")
                             for k in tagger_buttons)
            saved = dict(saved or {})
            # Legacy taggers retain their shared threshold behavior. Each
            # modern tagger remembers its own manual adjustments per tab.
            previous_slot = previous_key if previous_key in MODERN_MODELS else "legacy"
            slot = key if key in MODERN_MODELS else "legacy"
            saved[previous_slot] = (float(gen_value), float(char_value))
            defaults = MODERN_MODELS[key]["thresholds"] if key in MODERN_MODELS else (0.35, 0.90)
            thresholds = saved.get(slot, defaults)
            return (key, *variants, *thresholds, saved, _cl_guide_update(key))

        def make_select_handler(key):
            def handler(previous_key, gen_value, char_value, saved):
                return select_tagger(key, previous_key, gen_value, char_value, saved)
            return handler

        def paste_image(payload, request: gr.Request):
            # Decode the browser clipboard payload without touching tagger
            # settings, existing tags or the previously loaded image on failure.
            if not isinstance(payload, str) or not payload or payload.startswith("error:"):
                try:
                    return native_image(request), "Image ready. Click Generate Tags."
                except Exception as exc:
                    return gr.update(), str(exc)
            try:
                from PIL import ImageOps
                header, sep, encoded = payload.partition(",")
                if not sep or header.lower() not in {
                    "data:image/png;base64", "data:image/jpeg;base64",
                    "data:image/webp;base64", "data:image/gif;base64",
                    "data:image/bmp;base64",
                }:
                    return gr.update(), "Unsupported clipboard image format."
                if len(encoded) > 32 * 1024 * 1024:
                    return gr.update(), "Clipboard image exceeds 24 MiB."
                raw = base64.b64decode(encoded, validate=True)
                if len(raw) > 24 * 1024 * 1024:
                    return gr.update(), "Clipboard image exceeds 24 MiB."
                with Image.open(io.BytesIO(raw)) as im:
                    if im.width * im.height > 50_000_000:
                        return gr.update(), "Clipboard image is too large."
                    return ImageOps.exif_transpose(im).convert("RGB"), "Image ready. Click Generate Tags."
            except Exception:
                return gr.update(), "Could not read the clipboard image."

        paste_btn.click(
            fn=paste_image,
            inputs=[paste_payload],
            outputs=[image_input, status],
            _js=r"""
            async (_) => {
                try {
                    if (!navigator.clipboard || typeof navigator.clipboard.read !== 'function') {
                        return ['error:Clipboard image access is unavailable. Open Forge through localhost or HTTPS.'];
                    }
                    const items = await navigator.clipboard.read();
                    let blob = null;
                    const formats = ['image/png', 'image/jpeg', 'image/webp', 'image/gif', 'image/bmp'];
                    for (const item of items) {
                        const format = formats.find(type => item.types.includes(type));
                        if (format) {
                            blob = await item.getType(format);
                            break;
                        }
                    }
                    if (!blob) return ['error:No image found in the clipboard.'];
                    if (blob.size > 24 * 1024 * 1024) return ['error:Clipboard image exceeds 24 MiB. Use the normal image upload.'];
                    const data = await new Promise((resolve, reject) => {
                        const reader = new FileReader();
                        reader.onload = () => resolve(reader.result);
                        reader.onerror = () => reject(new Error('Cannot read clipboard image'));
                        reader.readAsDataURL(blob);
                    });
                    return [data];
                } catch (error) {
                    return ['error:Clipboard access failed. Allow clipboard access in the browser.'];
                }
            }
            """,
            queue=False,
        )

        def image_changed(image):
            return ("Image ready. Click Generate Tags." if image is not None
                    else "Upload or paste an image, then click Generate Tags.")

        image_input.change(fn=image_changed, inputs=[image_input], outputs=[status], queue=False)

        for key, button in tagger_buttons.items():
            button.click(
                fn=make_select_handler(key),
                inputs=[selected_tagger, gen_slider, char_slider, threshold_state],
                outputs=[selected_tagger, *tagger_buttons.values(), gen_slider, char_slider, threshold_state, model_setup_guide],
            )

        # Inference is deliberately manual: neither model selection, image
        # input, nor changing settings starts model loading or tagging.
        generate_btn.click(
            fn=generate_tags,
            inputs=[image_input, selected_tagger, gen_slider, char_slider, negative_words, prompt_enhance_enabled, enhance_strength],
            outputs=[out_tags, status, model_setup_guide],
        )

        send_btn.click(
            fn=None,
            inputs=[out_tags],
            outputs=[],
            js=js_replace_prompt_and_scroll,
        )

    return [out_tags]

