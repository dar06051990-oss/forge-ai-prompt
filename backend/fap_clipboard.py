"""Native Windows clipboard fallback adapted from ImageLoaderPlus."""
import sys
from pathlib import Path
from PIL import Image, ImageOps

def native_image(request):
    # Never expose the server desktop clipboard to remote clients.
    client = getattr(request, "client", None)
    if getattr(client, "host", None) not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        raise ValueError("Native clipboard is available only on the local Forge computer.")
    if sys.platform != "win32":
        raise ValueError("Native clipboard is available only on Windows.")
    from PIL import ImageGrab
    data = ImageGrab.grabclipboard()
    def convert(im):
        if im.width * im.height > 50_000_000:
            raise ValueError("Clipboard image is too large.")
        return ImageOps.exif_transpose(im).convert("RGB")
    if isinstance(data, list):
        for name in data:
            path = Path(name)
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif"}:
                with Image.open(path) as im:
                    return convert(im)
    if isinstance(data, Image.Image):
        return convert(data)
    raise ValueError("No supported image in Windows clipboard.")
