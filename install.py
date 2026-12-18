"""Independent startup checks for Forge AI Prompt components."""
import sys
import traceback
from pathlib import Path
import importlib


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))
    failed = False
    try:
        import runtime_install
    except Exception:
        traceback.print_exc()
        return 1
    for label, module in (("Runtime", "runtime_install"), ("Tagger", "tagger_install"), ("Detector", "fap_detector")):
        try:
            mod = importlib.import_module(module)
            message = mod.startup_install() if label == "Runtime" else mod.startup_install(runtime_install)
            if message and message != "Runtime and Python dependencies already present; skipping installation.":
                for line in message.splitlines():
                    print(f"[Forge AI Prompt: {label} installer] {line}", flush=True)
                failed |= message.startswith("ERROR:") or "Detector requires existing compatible Forge packages:" in message
        except Exception as exc:
            failed = True
            print(f"[Forge AI Prompt: {label} installer] ERROR: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
