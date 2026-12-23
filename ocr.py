"""OCR local pour les photos et pages PDF scannées."""

import os
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image


def local_ocr(image: bytes, timeout_seconds=30) -> str:
    executable = shutil.which(os.environ.get("MAINTIDOC_TESSERACT", "tesseract"))
    try:
        if executable:
            return subprocess.run(
                [executable, "stdin", "stdout", "--psm", "11"], input=image,
                capture_output=True, check=True, timeout=min(5, timeout_seconds),
            ).stdout.decode("utf-8", errors="replace")
        if os.name == "nt":
            script = Path(__file__).with_name("windows-ocr.ps1")
            with TemporaryDirectory() as directory:
                path = Path(directory) / "capture.jpg"
                path.write_bytes(image)
                return subprocess.run(
                    ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                     "-File", str(script), str(path)], capture_output=True, check=True, timeout=timeout_seconds,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                ).stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return ""
    return ""


def larger_ocr_image(data):
    with Image.open(BytesIO(data)) as image:
        if max(image.size) >= 960:
            return data
        scale = 960 / max(image.size)
        larger = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        larger.save(buffer, format="PNG")
        return buffer.getvalue()
