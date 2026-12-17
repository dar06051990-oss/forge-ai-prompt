# taggers_core.py
# Core taggers for Forge extension "Tagger Prompt"
# Expects models_root to contain subfolders:
#   wd14, wd_swinv2_v3, wd_vit_v3, wd_eva_v3, wd_conv_v3, deepdanbooru, e621

from __future__ import annotations

from pathlib import Path


# ---------------- WD14 ----------------
class WD14Tagger:
    def __init__(self, models_root: str | Path):
        root = Path(models_root)
        self.model_dir = root / "wd14"

        self.session = None
        self.input_name = None
        self.out_name = None
        self.in_h = 448
        self.in_w = 448

        self.tag_names: list[str] = []
        self.rating_idx: list[int] = []
        self.general_idx: list[int] = []
        self.char_idx: list[int] = []

    def ensure_loaded(self):
        if self.session is not None:
            return

        if not self.model_dir.exists():
            raise FileNotFoundError(f"WD14 folder not found: {self.model_dir}")

        import csv
        import onnxruntime as ort
        from onnxruntime import InferenceSession

        onnx_path = None
        for name in ["model.onnx", "wd-v1-4-vit-tagger-v2.onnx", "wd-v1-4-swinv2-tagger-v2.onnx"]:
            p = self.model_dir / name
            if p.exists():
                onnx_path = p
                break

        if onnx_path is None:
            files = sorted(self.model_dir.glob("*.onnx"))
            if not files:
                raise FileNotFoundError(f".onnx file not found in {self.model_dir}")
            onnx_path = files[0]

        csv_path = self.model_dir / "selected_tags.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"selected_tags.csv not found in {self.model_dir}")

        providers = ["CPUExecutionProvider"]
        try:
            if "CUDAExecutionProvider" in set(ort.get_available_providers()):
                providers.insert(0, "CUDAExecutionProvider")
        except Exception:
            pass

        self.session = InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name

        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4:
            _, h, w, _ = shape
            if isinstance(h, int) and isinstance(w, int):
                self.in_h, self.in_w = h, w

        self.tag_names.clear()
        self.rating_idx.clear()
        self.general_idx.clear()
        self.char_idx.clear()

        with csv_path.open("r", newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f, delimiter=",", quotechar='"')
            for i, row in enumerate(rdr):
                cat = row.get("category", "")
                name = (row.get("name", "") or "").strip()
                if not name:
                    continue
                self.tag_names.append(name)
                if cat == "9":
                    self.rating_idx.append(i)
                elif cat == "0":
                    self.general_idx.append(i)
                elif cat == "4":
                    self.char_idx.append(i)

    def _prep(self, img_path: Path):
        import numpy as np
        from PIL import Image

        im = Image.open(img_path).convert("RGB").resize((self.in_w, self.in_h))
        arr = np.asarray(im, dtype=np.float32)
        arr = arr[:, :, ::-1]  # RGB -> BGR
        arr = arr[None, ...]
        return arr

    def predict(self, img_path: str | Path, gen_th: float = 0.35, use_char: bool = False, char_th: float = 0.90):
        return [t for t in self.predict_scores(img_path, gen_th, use_char, char_th).keys()]

    def predict_scores(
        self, img_path: str | Path, gen_th: float = 0.35, use_char: bool = False, char_th: float = 0.90
    ) -> dict[str, float]:
        self.ensure_loaded()
        p = Path(img_path)
        x = self._prep(p)
        probs = self.session.run(None, {self.input_name: x})[0][0].astype(float)

        out: dict[str, float] = {}
        for i in self.general_idx:
            pr = float(probs[i])
            if pr > gen_th:
                out[self.tag_names[i].replace("_", " ")] = pr

        if use_char:
            for i in self.char_idx:
                pr = float(probs[i])
                if pr > char_th:
                    out[self.tag_names[i].replace("_", " ")] = pr

        return out


# --- WD SwinV2 Tagger v3 (compatible with WD14Tagger by format) ---
class WDSwinV2V3Tagger(WD14Tagger):
    def __init__(self, models_root: str | Path):
        root = Path(models_root)
        self.model_dir = root / "wd_swinv2_v3"

        self.session = None
        self.input_name = None
        self.out_name = None
        self.in_h = 448
        self.in_w = 448

        self.tag_names: list[str] = []
        self.rating_idx: list[int] = []
        self.general_idx: list[int] = []
        self.char_idx: list[int] = []


class WDViTV3Tagger(WD14Tagger):
    def __init__(self, models_root: str | Path):
        super().__init__(models_root)
        self.model_dir = Path(models_root) / "wd_vit_v3"


class WDEVAV3Tagger(WD14Tagger):
    def __init__(self, models_root: str | Path):
        super().__init__(models_root)
        self.model_dir = Path(models_root) / "wd_eva_v3"


class WDConvV3Tagger(WD14Tagger):
    def __init__(self, models_root: str | Path):
        super().__init__(models_root)
        self.model_dir = Path(models_root) / "wd_conv_v3"


# --------------- DeepDanbooru ---------------
class DeepDanbooruTagger:
    def __init__(self, models_root: str | Path):
        root = Path(models_root)
        self.model_dir = root / "deepdanbooru"

        self.session = None
        self.input_name = None
        self.out_name = None
        self.in_h = 512
        self.in_w = 512
        self.tags: list[str] = []

    def ensure_loaded(self):
        if self.session is not None:
            return

        if not self.model_dir.exists():
            raise FileNotFoundError(f"DeepDanbooru folder not found: {self.model_dir}")

        import onnxruntime as ort
        from onnxruntime import InferenceSession

        onnx_path = self.model_dir / "model.onnx"
        if not onnx_path.exists():
            files = sorted(self.model_dir.glob("*.onnx"))
            if not files:
                raise FileNotFoundError(f"model.onnx (or any .onnx file) not found in {self.model_dir}")
            onnx_path = files[0]

        tags_path = self.model_dir / "tags.txt"
        if not tags_path.exists():
            raise FileNotFoundError(f"tags.txt not found in {self.model_dir}")

        providers = ["CPUExecutionProvider"]
        try:
            if "CUDAExecutionProvider" in set(ort.get_available_providers()):
                providers.insert(0, "CUDAExecutionProvider")
        except Exception:
            pass

        self.session = InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name

        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4:
            _, h, w, _ = shape
            if isinstance(h, int) and isinstance(w, int):
                self.in_h, self.in_w = h, w

        self.tags = [
            line.strip()
            for line in tags_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()
        ]

    def _prep(self, img_path: Path):
        import numpy as np
        from PIL import Image

        im = Image.open(img_path).convert("RGB").resize((self.in_w, self.in_h))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = arr[None, ...]
        return arr

    def predict(self, img_path: str | Path, gen_th: float = 0.5, *_):
        return [t for t in self.predict_scores(img_path, gen_th).keys()]

    def predict_scores(self, img_path: str | Path, gen_th: float = 0.5, *_ignore) -> dict[str, float]:
        self.ensure_loaded()
        p = Path(img_path)
        x = self._prep(p)
        probs = self.session.run(None, {self.input_name: x})[0][0]

        out: dict[str, float] = {}
        for i, pr in enumerate(probs):
            pr = float(pr)
            if pr >= gen_th:
                tag = (self.tags[i] if i < len(self.tags) else f"tag_{i}").replace("_", " ")
                out[tag] = pr
        return out


# ---------------- E621 ----------------
class E621Tagger:
    def __init__(self, models_root: str | Path):
        root = Path(models_root)
        self.model_dir = root / "e621"

        self.session = None
        self.input_name = None
        self.out_name = None
        self.in_h = 448
        self.in_w = 448

        self.tag_names: list[str] = []
        self.rating_idx: list[int] = []
        self.general_idx: list[int] = []
        self.char_idx: list[int] = []

    def ensure_loaded(self):
        if self.session is not None:
            return

        if not self.model_dir.exists():
            raise FileNotFoundError(f"E621 folder not found: {self.model_dir}")

        import csv
        import onnxruntime as ort
        from onnxruntime import InferenceSession

        onnx_path = self.model_dir / "model.onnx"
        if not onnx_path.exists():
            files = sorted(self.model_dir.glob("*.onnx"))
            if not files:
                raise FileNotFoundError(f".onnx file not found in {self.model_dir}")
            onnx_path = files[0]

        csv_path = self.model_dir / "selected_tags.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"selected_tags.csv not found in {self.model_dir}")

        providers = ["CPUExecutionProvider"]
        try:
            if "CUDAExecutionProvider" in set(ort.get_available_providers()):
                providers.insert(0, "CUDAExecutionProvider")
        except Exception:
            pass

        self.session = InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name

        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4:
            _, h, w, _ = shape
            if isinstance(h, int) and isinstance(w, int):
                self.in_h, self.in_w = h, w

        self.tag_names.clear()
        self.rating_idx.clear()
        self.general_idx.clear()
        self.char_idx.clear()

        with csv_path.open("r", newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f, delimiter=",", quotechar='"')
            for i, row in enumerate(rdr):
                cat = row.get("category", "")
                name = (row.get("name", "") or "").strip()
                if not name:
                    continue
                self.tag_names.append(name)
                if cat == "9":
                    self.rating_idx.append(i)
                elif cat == "0":
                    self.general_idx.append(i)
                elif cat == "4":
                    self.char_idx.append(i)

    def _prep(self, img_path: Path):
        import numpy as np
        from PIL import Image

        im = Image.open(img_path).convert("RGB").resize((self.in_w, self.in_h))
        arr = np.asarray(im, dtype=np.float32)
        arr = arr[:, :, ::-1]  # RGB -> BGR
        arr = arr[None, ...]
        return arr

    def predict(self, img_path: str | Path, gen_th: float = 0.35, use_char: bool = False, char_th: float = 0.90):
        return [t for t in self.predict_scores(img_path, gen_th, use_char, char_th).keys()]

    def predict_scores(
        self, img_path: str | Path, gen_th: float = 0.35, use_char: bool = False, char_th: float = 0.90
    ) -> dict[str, float]:
        self.ensure_loaded()
        p = Path(img_path)
        x = self._prep(p)
        probs = self.session.run(None, {self.input_name: x})[0][0].astype(float)

        out: dict[str, float] = {}
        for i in self.general_idx:
            pr = float(probs[i])
            if pr > gen_th:
                out[self.tag_names[i].replace("_", " ")] = pr

        if use_char:
            for i in self.char_idx:
                pr = float(probs[i])
                if pr > char_th:
                    out[self.tag_names[i].replace("_", " ")] = pr

        return out


# Modern taggers, experimental integration (2026-12-09).
# Only the selected model is loaded. No dependency installation or remote Python.
# See MODERN_MODELS.md for upstream model cards and export provenance.
MODERN_MODELS = {
    "pixai_v1": dict(label="PixAI v1", repo="Mexes/pixai-tagger-v1.0-onnx-fp32-fp16-int8",
        files=("model_fp16.onnx", "selected_tags.csv"), size=1008, count=30877,
        prep="pixai", logits=False, thresholds=(0.17, 0.27)),
    "haruka_large": dict(label="Haruka Large", repo="KaraKaraWitch/haruka-tagger-large",
        files=("haruka-tagger.onnx", "haruka-tagger_metadata.json"), size=448, count=98782,
        prep="haruka", logits=True, thresholds=(0.35, 0.35)),
    "camie_v2": dict(label="Camie v2", repo="Camais03/camie-tagger-v2",
        files=("camie-tagger-v2.onnx", "camie-tagger-v2-metadata.json"), size=512, count=70527,
        prep="camie", logits=True, thresholds=(0.49, 0.8)),
    "wd_canary": dict(label="WD Canary", repo="ashen-sensored/wd-eva02-tagger-2026-canary",
        files=("model.safetensors", "selected_tags.csv"), size=448, count=16473,
        prep="canary", logits=True, thresholds=(0.61, 0.85)),
    "anime_huge": dict(label="Anime Huge", repo="itterative/convnextv2_huge.dbv4-full-onnx",
        files=("model.onnx", "selected_tags.csv", "model.onnx_data"), size=512, count=12476,
        prep="anime", logits=True, thresholds=(0.38, 0.51)),
    "cl_v201a": dict(label="CL v2.01a", repo="cella110n/cl_tagger_v2",
        files=("v2_01a/model.onnx", "v2_01a/model_vocabulary.json", "v2_01a/model.onnx.data"),
        size=384, count=None, prep="cl", logits=True, thresholds=(0.55, 0.55)),
}


def _modern_category(value):
    aliases = {"0": "general", "1": "artist", "3": "copyright", "4": "character",
               "5": "meta", "9": "rating", "characters": "character",
               "general_tags": "general", "character_tags": "character"}
    value = str(value).strip().lower()
    return aliases.get(value, value)


def _modern_labels(path, expected):
    """Preserve output-index order. Never silently omit a vocabulary row."""
    import csv
    import json
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels = [(str(row["name"]), _modern_category(row["category"])) for row in rows]
    else:
        with path.open(encoding="utf-8-sig") as stream:
            meta = json.load(stream)
        if "dataset_info" in meta:
            meta = meta["dataset_info"]["tag_mapping"]
        names = meta["idx_to_tag"]
        cats = meta["tag_to_category"]
        if isinstance(names, dict):
            names = [names[str(i)] for i in range(len(names))]
        labels = [(str(name), _modern_category(cats.get(name, "unknown"))) for name in names]
    # CL exports may have different vocabulary sizes. Preserve every index
    # and validate against the actual ONNX output in _modern_scores.
    if not labels or any(not name.strip() for name, _ in labels):
        raise ValueError(f"Empty vocabulary or tag name in {path.name}")
    if expected is not None and len(labels) != expected:
        raise ValueError(f"Vocabulary mismatch in {path.name}: got {len(labels)}, expected {expected}")
    if not any(cat == "general" for _, cat in labels):
        raise ValueError(f"No general category in {path.name}; check vocabulary format.")
    return labels


def _modern_image(image, mode, size):
    import numpy as np
    from PIL import Image
    if not isinstance(image, Image.Image):
        with Image.open(image) as source:
            return _modern_image(source, mode, size)
    if mode in ("haruka", "anime", "canary"):
        rgba = image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, "white")
        bg.alpha_composite(rgba)
        image = bg.convert("RGB")
    else:
        image = image.convert("RGB")
    bicubic = Image.Resampling.BICUBIC
    if mode == "cl":
        image = image.resize((size, size), bicubic)
    elif mode in ("anime", "canary"):
        # Square padding before resize, as in the original WD/AnimeTIMM pipeline.
        side = max(image.size)
        canvas = Image.new("RGB", (side, side), "white")
        canvas.paste(image, ((side-image.width)//2, (side-image.height)//2))
        image = canvas.resize((size,size), bicubic)
    else:
        scale = size / max(image.size)
        rounding = round if mode == "pixai" else int
        w, h = (max(1, rounding(x * scale)) for x in image.size)
        color = {"pixai": (0,0,0), "haruka": (255,255,255), "camie": (124,116,104)}[mode]
        resized = image.resize((w,h), Image.Resampling.LANCZOS if mode == "camie" else bicubic)
        image = Image.new("RGB", (size,size), color)
        image.paste(resized, ((size-w)//2,(size-h)//2))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if mode == "canary":
        arr = arr[:,:,::-1]  # WD timm convention
    if mode in ("pixai","cl","canary"):
        arr = (arr - np.float32(0.5)) / np.float32(0.5)
    else:
        arr = (arr - np.array([0.485,0.456,0.406],np.float32)) / np.array([0.229,0.224,0.225],np.float32)
    return np.ascontiguousarray(arr.transpose(2,0,1)[None])


def _modern_scores(output, labels, logits, gen_th, use_char, char_th):
    import numpy as np
    p = np.asarray(output, dtype=np.float32)
    if p.shape == (1, len(labels)):
        p = p[0]
    elif p.shape != (len(labels),):
        raise ValueError(f"Model output shape {p.shape} does not match vocabulary ({len(labels)})")
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite model output")
    if logits:
        p = 1.0 / (1.0 + np.exp(-np.clip(p, -80.0, 80.0)))
    elif np.any((p < 0) | (p > 1)):
        raise ValueError("Expected probabilities, received values outside [0,1]")
    results = {}
    for idx in np.argsort(-p, kind="stable"):
        name, category = labels[int(idx)]
        score = float(p[idx])
        # Preserve the old UI semantics: general and character only.
        if (category == "general" and score > gen_th) or (use_char and category == "character" and score > char_th):
            results[name.replace("_"," ")] = score
    return results


class ModernTagger:
    def __init__(self, models_root, key):
        self.key = key
        self.spec = MODERN_MODELS[key]
        self.model_dir = Path(models_root) / key
        self.model_path = self.model_dir / self.spec["files"][0]
        self.labels = None
        self.session = None
        self.model = None
        self.logits = self.spec["logits"]
        self.ensure_assets = None  # optional lazy downloader supplied by the UI
        self.memory_guard = None  # optional request-scoped Forge RAM guard

    def _pixai_assets(self, filename):
        names = (filename, self.spec["files"][1])
        if self.ensure_assets is not None:
            self.ensure_assets(names)
        else:
            for name in names:
                if not (self.model_dir / name).is_file():
                    raise FileNotFoundError(self.model_dir / name)
        return self.model_dir / filename

    def _pixai_cpu_guard(self):
        if self.memory_guard is not None:
            self.memory_guard(14, "PixAI v1 CPU FP32")
            return
        # The converter reports ~9.4 GB peak host usage for FP32 loading.
        # Keep additional headroom on machines also running Forge.
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("Cannot verify available RAM for PixAI CPU FP32: psutil is missing. No packages were changed.") from exc
        available = psutil.virtual_memory().available
        if available < 14 * 1024**3:
            raise RuntimeError(f"PixAI v1 CPU FP32 needs 14 GiB available RAM before loading; "
                               f"only {available/1024**3:.2f} GiB available. "
                               "Unload the generation model or close other applications. "
                               "No packages were changed.")

    def _load_pixai_session(self, ort, options):
        available = ort.get_available_providers()
        print(f"[Tagger Prompt] PixAI v1: available ONNX providers: {available}", flush=True)
        for provider in ("CUDAExecutionProvider", "DmlExecutionProvider"):
            if provider not in available:
                continue
            path = self._pixai_assets("model_fp16.onnx")
            if self.memory_guard is not None:
                self.memory_guard(5, "PixAI v1 FP16")
            session = None
            try:
                if provider == "DmlExecutionProvider":
                    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                session = ort.InferenceSession(str(path), sess_options=options,
                                               providers=[provider, "CPUExecutionProvider"])
                if provider not in session.get_providers():
                    raise RuntimeError(f"{provider} failed to initialise")
            except Exception as exc:
                print(f"[Tagger Prompt] PixAI v1: {provider} unavailable: {exc}", flush=True)
                del session
                continue
            self.model_path = path
            return session
        # Never silently run the FP16 graph on CPU. Use the full-precision export.
        self._pixai_cpu_guard()
        path = self._pixai_assets("model.onnx")
        self._pixai_cpu_guard()  # check again after a potentially large download
        print("[Tagger Prompt] PixAI v1: CPU FP32 fallback (slower than GPU)", flush=True)
        self.model_path = path
        return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def ensure_loaded(self):
        if self.session is not None or self.model is not None:
            return
        spec = self.spec
        if self.key != "pixai_v1":
            self.labels = _modern_labels(self.model_dir / spec["files"][1], spec["count"])
        if self.key == "wd_canary":
            try:
                import torch
                import timm
                from safetensors.torch import load_file
            except ImportError as exc:
                raise RuntimeError("WD Canary needs existing torch, timm and safetensors. No packages were changed.") from exc
            self.device = "cpu"
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info()
                if free >= 3 * 1024**3:
                    self.device = "cuda"
            model = timm.create_model("eva02_large_patch14_448", pretrained=False,
                                      num_classes=spec["count"])
            model.load_state_dict(load_file(str(self.model_path), device="cpu"), strict=True)
            self.model = model.eval().to(self.device)
            print(f"[Tagger Prompt] {spec['label']}: PyTorch {self.device}")
            return

        import onnxruntime as ort
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0,"CUDAExecutionProvider")
        if self.key == "pixai_v1":
            self.session = self._load_pixai_session(ort, options)
            self.labels = _modern_labels(self.model_dir / spec["files"][1], spec["count"])
        else:
            self.session = ort.InferenceSession(str(self.model_path), sess_options=options, providers=providers)
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError("Unexpected ONNX input count")
        inp = inputs[0]
        if len(inp.shape) != 4:
            raise ValueError(f"Unexpected ONNX input shape: {inp.shape}")
        for actual, expected in zip(inp.shape, (1,3,spec["size"],spec["size"])):
            if isinstance(actual,int) and actual != expected:
                raise ValueError(f"Unexpected ONNX input shape: {inp.shape}")
        self.input_name = inp.name
        self.input_type = inp.type
        outputs = self.session.get_outputs()
        self.output_name = ("prediction" if self.key == "pixai_v1" else
                            "logits" if self.key in ("haruka_large","cl_v201a") else
                            outputs[1].name if self.key == "camie_v2" and len(outputs) >= 2 else outputs[0].name)
        if self.key == "anime_huge":
            names = [out.name for out in outputs]
            if "logits" in names:
                self.output_name = "logits"
            elif "prediction" in names:
                self.output_name = "prediction"
                self.logits = False
            elif len(outputs) != 1:
                raise ValueError(f"Unknown Anime Huge output format: {names}")
        if self.output_name not in [out.name for out in outputs]:
            raise ValueError(f"Expected output {self.output_name}; found {[out.name for out in outputs]}")
        active = self.session.get_providers()
        print(f"[Tagger Prompt] {spec['label']}: {active}")

    def predict_scores(self, image, gen_th=0.35, use_char=False, char_th=0.90):
        import numpy as np
        self.ensure_loaded()
        x = _modern_image(image, self.spec["prep"], self.spec["size"])
        if self.model is not None:
            import torch
            with torch.inference_mode():
                out = self.model(torch.from_numpy(x).to(self.device)).float().cpu().numpy()
        else:
            if self.input_type == "tensor(float16)":
                x = x.astype(np.float16)
            elif self.input_type != "tensor(float)":
                raise ValueError(f"Unsupported input dtype: {self.input_type}")
            out = self.session.run([self.output_name], {self.input_name: x})[0]
        return _modern_scores(out, self.labels, self.logits, gen_th, use_char, char_th)

    def predict(self, image, gen_th=0.35, use_char=False, char_th=0.90):
        return list(self.predict_scores(image,gen_th,use_char,char_th))

    def close(self):
        self.session = None
        if self.model is not None:
            self.model = None
            if self.device == "cuda":
                import torch
                torch.cuda.empty_cache()
