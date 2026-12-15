"""
Reading stage: text for each cell crop.

Primary reader: HeOCR's line reader (heocr-reader-modern, Apache-2.0), a small CRNN made for one
printed line of modern Hebrew with digits and Latin in it. On CPU it reads a cell in ~10 ms.

Fallback: Tesseract with HeOCR's fine-tuned Hebrew model, for the cells the line reader is
unsure about. Both run here, on this server. Nothing leaves it.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

TESSDATA = os.environ.get("TESSDATA_DIR", "/app/tessdata")
HEBREW_MODEL = os.environ.get("HEBREW_MODEL", "heocr_modern_measured")
UNSURE = 85            # below this line-reader confidence, Tesseract reads the cell too
MAX_FALLBACKS = 24     # bound on Tesseract calls per scan (each is a separate process)


@dataclass
class Reading:
    text: str
    conf: float        # 0..100
    engine: str


_reader = None
_reader_error = ""


def line_reader():
    """Load the line reader once per process. None if it cannot run here."""
    global _reader, _reader_error
    if _reader is None and not _reader_error:
        try:
            from heocr.models import LINE_READER, locate
            from heocr.ocr.crnn import CrnnReader
            _reader = CrnnReader(locate(LINE_READER), LINE_READER.sha256)
            _reader.min_confidence = None      # we want every reading, with its confidence
        except Exception as exc:               # missing package or model: Tesseract alone
            _reader_error = f"{type(exc).__name__}: {exc}"
    return _reader


def status() -> dict:
    tess_models = []
    try:
        tess_models = sorted(f[:-12] for f in os.listdir(TESSDATA) if f.endswith(".traineddata"))
    except OSError:
        pass
    line_reader()
    return {
        "line_reader": _reader is not None,
        "line_reader_error": _reader_error,
        "tesseract_models": tess_models,
        "hebrew_installed": HEBREW_MODEL in tess_models or "heb" in tess_models or _reader is not None,
    }


def _tesseract(img: np.ndarray, lang: str, extra: str = "") -> Reading:
    import pytesseract
    config = f'--tessdata-dir "{TESSDATA}" --oem 1 --psm 7 {extra}'.strip()
    try:
        data = pytesseract.image_to_data(Image.fromarray(img), lang=lang, config=config,
                                         output_type=pytesseract.Output.DICT, timeout=20)
    except Exception:
        return Reading("", 0.0, "tesseract-failed")
    words, confs = [], []
    for w, c in zip(data["text"], data["conf"]):
        w = (w or "").strip()
        if w:
            words.append(w)
            confs.append(float(c))
    if not words:
        return Reading("", 0.0, f"tesseract:{lang}")
    # Tesseract returns Hebrew words left to right on the page; flip them to reading order
    if any("א" <= ch <= "ת" for ch in "".join(words)):
        words = words[::-1]
    return Reading(" ".join(words), float(min(confs)), f"tesseract:{lang}")


def _tess_lang() -> str:
    for name in (HEBREW_MODEL, "heb"):
        if os.path.exists(os.path.join(TESSDATA, name + ".traineddata")):
            return name
    return "eng"


def read_cells(crops: list, progress=lambda *_: None) -> list:
    """One Reading per crop (gray uint8, dark text on white), from the line reader alone."""
    out = [Reading("", 0.0, "none") for _ in crops]
    rd = line_reader()
    if rd is None:
        # no line reader on this server: Tesseract reads everything (slower)
        lang = _tess_lang()
        for i, c in enumerate(crops):
            out[i] = _tesseract(c, lang)
            if i % 10 == 0:
                progress(i, len(crops))
        return out
    pil = [Image.fromarray(c) for c in crops]
    batch = 24
    for i in range(0, len(pil), batch):
        readings = rd.read_many(pil[i:i + batch], word_confidence=False)
        for j, r in enumerate(readings):
            if r is not None:
                out[i + j] = Reading(r.text.strip(), 100.0 * float(r.confidence or 0.0), "line-reader")
        progress(min(i + batch, len(pil)), len(pil))
    return out


def second_opinion(crop: np.ndarray, kind: str) -> Reading:
    """Tesseract on one cell: digits-only for numbers, the Hebrew model for names."""
    if kind in ("phone", "date", "time"):
        return read_digits(crop)
    return _tesseract(crop, _tess_lang())


def read_digits(crop: np.ndarray) -> Reading:
    """A second opinion for a number: Tesseract restricted to digits and separators."""
    return _tesseract(crop, "eng", "-c tessedit_char_whitelist=0123456789/:.-+")
