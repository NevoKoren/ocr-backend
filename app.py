"""
מחלץ אנשי קשר — שרת
Extracts (Hebrew name, Israeli mobile) pairs from a phone photo of a
spreadsheet displayed on a computer screen.

Pipeline
--------
Reading the whole photo at once fails: the table is a fraction of the frame,
so the row text lands around 12px tall and Tesseract needs roughly 30px. And
a page-wide read has to guess at a multi-column layout it can't see.

Both columns therefore get the same treatment — locate, then crop and enlarge
that one column and read it alone:

  1. LOCATE PHONES — cheap pass over a downscaled copy, digits only, to find
                     where the phone column sits and where the data rows are.
  2. READ PHONES   — re-read that column, cropped from the full-resolution
                     original and enlarged. On a test sheet this went from 15
                     of 20 rows to 19 of 20 and corrected a wrong digit.
  3. LOCATE NAMES  — find the "שם מלא" heading and take its column band. If the
                     heading can't be read, fall back to the band occupied by
                     the rightmost Hebrew cell of each data row.
  4. READ NAMES    — read that band alone, cropped and enlarged.

Then the two are paired by vertical position.

Findings that drove this, all contrary to the obvious approach:

  * Plain grayscale beats denoise + CLAHE + unsharp masking. At this text size
    the filtering erased thin strokes: 25 phones found versus 7 on the same
    photo. There is no preprocessing chain here on purpose.
  * PSM 11 (sparse text) beats PSM 6 (uniform block) roughly fourfold when
    scanning a whole page — a spreadsheet is not a block of prose. But once a
    single column has been cropped out, it IS a uniform block, and PSM 6 wins.
  * An isolated column strip vastly outperforms reading a multi-column region,
    which is why stages 3 and 4 mirror stages 1 and 2 rather than reading the
    whole right-hand side of the sheet at once.

Why the name column sits at the right: these sheets are right-to-left, so
"שם מלא" is column A or B and every other Hebrew column (role, unit, rank,
status, notes) falls to its left. Picking the longest or most confident Hebrew
cell instead reliably picks a role like "לוחם ימי גברים" over the actual name.
"""

from __future__ import annotations

import asyncio
import datetime
import io
import json
import logging
import os
import queue
import re
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image, ImageOps

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("extractor")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_SOURCE_WIDTH = 4000       # cap the original, for memory
# Left at 1800 deliberately. Narrowing it to 1600 or 1400 is faster, but on one
# real sheet it cost a row of phone numbers, and the whole run only got about a
# second shorter — the time goes on the full-page read, not here.
LOCATE_WIDTH = 1800           # the cheap first pass runs here
TARGET_DIGIT_PX = 30          # Tesseract's comfort zone for digit height
TARGET_NAME_PX = 48           # measured: 44-56 clearly beats 36 on faint text
MAX_CROP_PIXELS = 3_000_000   # ceiling on any single enlarged crop

TIME_BUDGET_SECONDS = float(os.getenv("TIME_BUDGET_SECONDS", "95"))

NAME_LANG = os.getenv("NAME_LANG", "heb")
DIGITS_ONLY = "0123456789-"

# Overridable so the column-finding logic can be exercised without Hebrew
# traineddata installed.
LETTERS = re.compile(os.getenv("LETTER_CLASS", r"[\u05D0-\u05EA]"))
NON_NAME = re.compile(os.getenv("NON_NAME_CLASS",
                                r"[^\u05D0-\u05EA\u0027\u0022\s\-׳״]"))
NAME_HEADER = re.compile(os.getenv("NAME_HEADER", r"מלא|^שם$"))

# Column headings and stock cell values that are never a person's name.
NOT_A_NAME = {
    "שם", "שמות", "מלא", "טלפון", "נייד", "פלאפון", "מספר", "אישי", "תז",
    "משפחה", "פרטי", "איש", "קשר", "כתובת", "מייל", "תפקיד", "רמה", "סוג",
    "גיל", "דרגה", "סמכות", "יחידה", "הערות", "סטטוס", "שעת", "זימון",
    "מתחקר", "המתחקר", "שבוע", "בדיקה", "התייצבות", "במגן",
}

app = FastAPI(title="Hebrew contact extractor", version="3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


@dataclass
class Word:
    text: str
    x: int
    y: float          # vertical centre
    height: int
    width: int
    conf: float

    @property
    def right(self) -> int:
        return self.x + self.width


@dataclass
class Contact:
    name: str
    phone: str
    confidence: int
    time: str = ""      # appointment time for this row, e.g. "08:30"
    date: str = ""      # per-row date if the sheet has one, else the sheet date


# --------------------------------------------------------------------------
# Phone parsing
# --------------------------------------------------------------------------

def normalize_phone(raw: str) -> str | None:
    """Return a clean 05XXXXXXXX string, or None if it isn't an Israeli mobile."""
    digits = re.sub(r"\D", "", raw or "")
    if digits.startswith("00972"):
        digits = "0" + digits[5:]
    elif digits.startswith("972"):
        digits = "0" + digits[3:]
    if len(digits) == 9 and digits.startswith("5"):
        digits = "0" + digits           # leading zero cropped or dropped
    return digits if re.fullmatch(r"05\d{8}", digits) else None


# --------------------------------------------------------------------------
# OCR helpers
# --------------------------------------------------------------------------

def read_words(image: np.ndarray, psm: int, lang: str,
               whitelist: str | None = None) -> list[Word]:
    config = f"--oem 1 --psm {psm}"
    if whitelist:
        # Quoted: pytesseract splits the config with shlex, so an unquoted
        # whitelist containing a space silently loses everything after it.
        config += f' -c "tessedit_char_whitelist={whitelist}"'
    data = pytesseract.image_to_data(image, lang=lang, config=config,
                                     output_type=pytesseract.Output.DICT)
    words: list[Word] = []
    for i, raw in enumerate(data["text"]):
        text = (raw or "").strip()
        conf = float(data["conf"][i])
        if not text or conf < 0:
            continue
        h = int(data["height"][i])
        words.append(Word(text, int(data["left"][i]),
                          int(data["top"][i]) + h / 2, h,
                          int(data["width"][i]), conf))
    return words


def enlarge(crop: np.ndarray, scale: float) -> tuple[np.ndarray, float]:
    """Scale a crop toward Tesseract's comfortable text size, within a pixel
    ceiling so a big photo can't blow the container's memory."""
    h, w = crop.shape[:2]
    if h * w * scale * scale > MAX_CROP_PIXELS:
        scale = max(1.0, (MAX_CROP_PIXELS / (h * w)) ** 0.5)
    if scale <= 1.02:
        return crop, 1.0
    return cv2.resize(crop, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC), scale


def group_rows(words: list[Word], tolerance: float) -> list[list[Word]]:
    rows: list[list[Word]] = []
    for w in sorted(words, key=lambda w: w.y):
        if rows and abs(w.y - rows[-1][0].y) <= tolerance:
            rows[-1].append(w)
        else:
            rows.append([w])
    for row in rows:
        row.sort(key=lambda w: -w.x)      # right-to-left reading order
    return rows


def split_cells(row: list[Word]) -> list[list[Word]]:
    """Split a row into cells. Words a space apart belong together; a gap of
    more than about 1.6 line-heights means a new column."""
    if not row:
        return []
    gap_limit = float(np.median([w.height for w in row])) * 1.6
    cells = [[row[0]]]
    for prev, current in zip(row, row[1:]):
        if prev.x - current.right > gap_limit:
            cells.append([current])
        else:
            cells[-1].append(current)
    return cells


def clean_name(cell: list[Word]) -> tuple[str, float] | None:
    parts, confs = [], []
    for w in cell:
        cleaned = NON_NAME.sub("", w.text).strip()
        if len(cleaned) < 2 or cleaned in NOT_A_NAME:
            continue
        parts.append(cleaned)
        confs.append(w.conf)
    if not parts:
        return None
    return " ".join(parts[:4]), float(np.mean(confs))


# --------------------------------------------------------------------------
# Stage 1 — locate the phone column
# --------------------------------------------------------------------------

def locate_phones(gray: np.ndarray) -> list[Word]:
    """Cheap wide pass, digits only. We don't trust the numbers it returns —
    only where on the page they are."""
    return [w for w in read_words(gray, psm=11, lang="eng", whitelist=DIGITS_ONLY)
            if normalize_phone(w.text)]


def phone_band(hits: list[Word], page_width: int) -> tuple[int, int]:
    """
    Horizontal extent of the phone column, taken from the numbers themselves
    plus a small margin.

    The margin matters more than it looks. Too wide and the strip swallows the
    table's black column rule, which reads as a giant vertical stroke and
    wrecks sparse-text detection — on a test sheet, widening the margin from
    0.35 to 0.6 of a cell width dropped the result from 19 rows to 3.
    """
    lefts = np.array([w.x for w in hits])
    rights = np.array([w.right for w in hits])
    margin = float(np.median(rights - lefts)) * 0.35
    return (max(2, int(lefts.min() - margin)),
            min(page_width - 2, int(rights.max() + margin)))


# --------------------------------------------------------------------------
# Stage 2 — re-read the phone column properly
# --------------------------------------------------------------------------

def read_phone_column(source: np.ndarray, band: tuple[int, int],
                      top: int, bottom: int, scale: float,
                      denoise: bool = False) -> list[tuple[float, str, float]]:
    """Returns (y in source coordinates, phone, confidence)."""
    x0, x1 = band
    crop = source[top:bottom, x0:x1]
    if crop.size == 0:
        return []
    if denoise:
        crop = cv2.medianBlur(crop, 5)
    enlarged, applied = enlarge(crop, scale)

    out: list[tuple[float, str, float]] = []
    for word in read_words(enlarged, psm=11, lang="eng", whitelist=DIGITS_ONLY):
        phone = normalize_phone(word.text)
        if phone:
            out.append((top + word.y / applied, phone, word.conf))
    return out


# --------------------------------------------------------------------------
# Stage 3 — find the name column
# --------------------------------------------------------------------------

def band_from_header(words: list[Word], row_height: int,
                     page_width: int) -> tuple[int, int] | None:
    """Find the "שם מלא" heading and return its column's horizontal extent.

    This is the most reliable signal available: the sheet labels its own
    columns, so we read the label instead of inferring the layout.
    """
    for word in words:
        if not NAME_HEADER.search(word.text):
            continue
        siblings = [w for w in words if abs(w.y - word.y) <= row_height * 0.45]
        for cell in split_cells(sorted(siblings, key=lambda w: -w.x)):
            if word not in cell:
                continue
            left = min(w.x for w in cell)
            right = max(w.right for w in cell)
            pad = (right - left) * 0.25
            band = (max(2, int(left - pad)), min(page_width - 2, int(right + pad)))
            if 0.03 * page_width < band[1] - band[0] < 0.45 * page_width:
                return band
    return None


def widen_to_content(anchor: tuple[int, int], words: list[Word],
                     row_height: float, page_width: int) -> tuple[int, int]:
    """
    Grow a band derived from a heading until it covers the cells beneath it.

    A heading label is usually narrower than its column — "שם מלא" is shorter
    than most full names — so cropping to the label alone slices the ends off
    long entries. The heading tells us WHICH column; the rows tell us how wide
    it really is. Percentiles rather than extremes, so one row that reads badly
    can't stretch the band into the neighbouring column.
    """
    lefts, rights = [], []
    for row in group_rows(words, tolerance=row_height * 0.45):
        for cell in split_cells(row):
            left = min(w.x for w in cell)
            right = max(w.right for w in cell)
            if right > anchor[0] and left < anchor[1]:      # overlaps the heading
                lefts.append(left)
                rights.append(right)
                break

    if len(lefts) < 3:
        return anchor

    left = float(np.percentile(lefts, 5))
    right = float(np.percentile(rights, 95))
    pad = (right - left) * 0.08
    return (max(2, int(min(left - pad, anchor[0]))),
            min(page_width - 2, int(max(right + pad, anchor[1]))))


def detect_columns(words: list[Word], page_width: int,
                   row_height: float) -> list[tuple[int, int]]:
    """
    Find the sheet's column boundaries from every word at once.

    Splitting each row on its own was the bug behind names like "לוחם ימי":
    one row's word gaps are noisy, and a single row where two columns happen to
    sit close together merges them permanently. Columns are a property of the
    whole sheet, so project every word onto the x axis and look for the vertical
    corridors that no word crosses. Those corridors are the column rules.
    """
    if not words:
        return []
    occupied = np.zeros(page_width + 2, dtype=bool)
    for w in words:
        occupied[max(0, w.x):min(page_width, w.right) + 1] = True

    # a corridor narrower than this is just the space between two words
    min_corridor = max(6, int(row_height * 0.45))

    columns: list[tuple[int, int]] = []
    start = None
    gap = 0
    for x in range(page_width + 2):
        if occupied[x]:
            if start is None:
                start = x
            elif gap and gap < min_corridor:
                pass                       # word spacing: stay in this column
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap >= min_corridor:
                    columns.append((start, x - gap))
                    start, gap = None, 0
    if start is not None:
        columns.append((start, page_width))

    return [c for c in columns if c[1] - c[0] >= row_height * 0.4]


def cells_in_column(words: list[Word], column: tuple[int, int],
                    row_height: float) -> dict[int, tuple[float, str, float]]:
    """Everything inside one column, grouped into rows."""
    x0, x1 = column
    inside = [w for w in words if w.x >= x0 - 2 and w.right <= x1 + 2]
    out: dict[int, tuple[float, str, float]] = {}
    for row in group_rows(inside, tolerance=row_height * 0.45):
        got = clean_name(row)
        if got:
            out[round(row[0].y / (row_height * 0.5))] = (row[0].y, got[0], got[1])
    return out


def choose_name_column(words: list[Word], page_width: int, row_height: float,
                       header_anchor: tuple[int, int] | None
                       ) -> tuple[int, int] | None:
    """
    Pick the column holding the names.

    If the "שם מלא" heading was read, use whichever column contains it — the
    sheet labelling itself is the best evidence available. Otherwise take the
    rightmost column that actually holds name-shaped text in most rows, because
    these sheets are right-to-left and every other Hebrew column (role, unit,
    rank, status) sits to the left of the name.
    """
    columns = detect_columns(words, page_width, row_height)
    if not columns:
        return None

    if header_anchor:
        centre = (header_anchor[0] + header_anchor[1]) / 2
        for column in columns:
            if column[0] <= centre <= column[1]:
                return column

    best: tuple[int, int] | None = None
    for column in sorted(columns, key=lambda c: -c[1]):     # rightmost first
        filled = cells_in_column(words, column, row_height)
        if len(filled) >= 3:
            best = column
            break
    return best


# The name column contains Hebrew letters and nothing else. Constraining the
# charset is the same trick that makes the phone column near-perfect: it strips
# out every Latin and digit confusion before they can happen.
# No quote characters here — pytesseract splits the config with shlex, so a
# stray quote makes the whole call fail, and the whole thing gets quoted in
# read_words so the space survives the split.
HEBREW_ALPHABET = "אבגדהוזחטיכלמנסעפצקרשתךםןףץ -"


def remove_rules(img: np.ndarray) -> np.ndarray:
    """Erase the table's own gridlines.

    A column strip carries a rule down each edge and one between every row,
    and where a rule touches a letter Tesseract sees a different glyph. The
    lines are found by morphological opening with a kernel far longer than any
    letter stroke, then painted out by inpainting rather than whitening, so the
    letter pixels a rule crosses get filled from their surroundings.
    """
    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return img
    inverted = 255 - img
    binary = cv2.threshold(inverted, 0, 255,
                           cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, int(w * 0.5)), 1)))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, int(h * 0.25)))))
    mask = cv2.dilate(cv2.bitwise_or(horizontal, vertical),
                      np.ones((3, 3), np.uint8), iterations=1)
    if not mask.any():
        return img
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


def sharpen(img: np.ndarray) -> np.ndarray:
    return cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0, 0), 1.2), -0.5, 0)


# label -> (preprocess, psm, whitelist)
NAME_VARIANTS: dict[str, tuple[str, int, str | None]] = {
    "plain/psm6":            ("plain",   6,  None),
    "sharp/psm6":            ("sharp",   6,  None),
    "plain/psm6/heb-only":   ("plain",   6,  HEBREW_ALPHABET),
    "sharp/psm6/heb-only":   ("sharp",   6,  HEBREW_ALPHABET),
    "nolines/psm6":          ("nolines", 6,  None),
    "nolines/psm6/heb-only": ("nolines", 6,  HEBREW_ALPHABET),
    "plain/psm4":            ("plain",   4,  None),
    "plain/psm11":           ("plain",  11,  None),
    "sharp/psm11/heb-only":  ("sharp",  11,  HEBREW_ALPHABET),
}

# Set NAME_VARIANT on the server to lock in one of the labels above once the
# /diagnose sweep has shown which wins on real sheets.
FORCED_VARIANT = os.getenv("NAME_VARIANT") or None


def apply_prep(image: np.ndarray, mode: str) -> np.ndarray:
    if mode == "sharp":
        return sharpen(image)
    if mode == "nolines":
        return sharpen(remove_rules(image))
    return image


def read_page(source: np.ndarray, budget_left: float) -> tuple[list[Word], str, float]:
    """
    Read the whole image exactly as it arrived — no crop, no enlargement, no
    filtering.

    Every transformation is a chance to destroy strokes that were legible to
    begin with: enlarging an 11px letter 2.8x with cubic interpolation turns
    JPEG ringing into strokes that were never there. Reading the original
    pixels avoids all of it, and the layout work then happens on the returned
    coordinates rather than on the image.

    Sparse mode goes first because on a real sheet it beat uniform-block mode
    by a mile — 125 words at confidence 79 against 48 words at confidence 24.
    A spreadsheet is not a block of prose, and telling Tesseract it is makes it
    force text into a layout that isn't there.
    """
    best: list[Word] = []
    best_letters: list[Word] = []
    label, best_conf = "none", 0.0
    for psm in (11, 6):
        if best and budget_left <= 0:
            break
        try:
            words = read_words(source, psm=psm, lang=f"{NAME_LANG}+eng")
        except pytesseract.TesseractError as exc:
            log.error("raw page read failed (psm %d): %s", psm, exc)
            continue
        # Scored on the letter words, but ALL words are returned: the date
        # banner and the time column are digits, and they'd be lost otherwise.
        keep = [w for w in words if LETTERS.search(w.text)]
        conf = float(np.mean([w.conf for w in keep])) if keep else 0.0
        log.info("  raw page psm%d: %d letter-words of %d, mean conf %.0f",
                 psm, len(keep), len(words), conf)
        # Word count alone is a bad score: a pass can return more words that are
        # mostly noise. Weight the count by how sure Tesseract is of them.
        if len(keep) * max(conf, 1.0) > len(best_letters) * max(best_conf, 1.0):
            best, best_letters, label, best_conf = words, keep, f"raw/psm{psm}", conf
        if len(best_letters) >= 20 and best_conf >= 60:
            break            # already good — don't pay for the second pass
    return best, label, best_conf


# --------------------------------------------------------------------------
# Appointment date and time
# --------------------------------------------------------------------------

# Times appear in several shapes across sheets: 8:30, 08:30, and 08:00:00 with
# a seconds component that Excel adds when the cell is formatted as a time. The
# seconds are matched so the token is recognised, then discarded. A colon often
# reads as a dot or a semicolon at this text size, so those count as separators.
TIME_TOKEN = re.compile(
    r"^([0-2]?\d)\s*[:;.\u05C3]\s*([0-5]\d)(?:\s*[:;.\u05C3]\s*([0-5]\d))?$")
NUMERIC_DATE = re.compile(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})$")

HEBREW_MONTHS = {
    "ינואר": 1, "פברואר": 2, "מרץ": 3, "מרס": 3, "אפריל": 4, "מאי": 5,
    "יוני": 6, "יולי": 7, "אוגוסט": 8, "ספטמבר": 9, "אוקטובר": 10,
    "נובמבר": 11, "דצמבר": 12,
}
# Months appear inflected — "ביולי" is "in July" — so allow a prefix letter.
MONTH_TOKEN = re.compile(r"^[בהלמו]?(" + "|".join(HEBREW_MONTHS) + r")$")

WEEKDAYS = ["ראשון", "שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת"]


def parse_time(text: str) -> str | None:
    match = TIME_TOKEN.match((text or "").strip())
    if not match:
        return None
    hour, minute = int(match.group(1)), int(match.group(2))
    return f"{hour:02d}:{minute:02d}" if hour <= 23 else None


def find_sheet_date(words: list[Word], row_height: float) -> dict | None:
    """
    Find the date banner that sits above the table.

    Two shapes appear: a written Hebrew date like "יום רביעי 15 ביולי 2026",
    and a numeric one like 15/07/2026. For the written form the day and year
    are separate words on the same line as the month, so the month is located
    first and its row is then searched for the rest.
    """
    for word in words:
        numeric = NUMERIC_DATE.match(word.text.strip())
        if numeric:
            day, month, year = (int(v) for v in numeric.groups())
            if year < 100:
                year += 2000
            if 1 <= day <= 31 and 1 <= month <= 12:
                return {"date": f"{year:04d}-{month:02d}-{day:02d}",
                        "date_text": word.text.strip()}

    for word in words:
        match = MONTH_TOKEN.match(word.text.strip())
        if not match:
            continue
        month = HEBREW_MONTHS[match.group(1)]
        line = [w for w in words if abs(w.y - word.y) <= row_height * 0.6]
        day = year = None
        weekday = ""
        for other in sorted(line, key=lambda w: -w.x):
            text = other.text.strip()
            if text in WEEKDAYS:
                weekday = text
            if not text.isdigit():
                continue
            value = int(text)
            if len(text) == 4 and 1900 <= value <= 2100:
                year = value
            elif day is None and 1 <= value <= 31:
                day = value
        if day is None:
            continue
        if year is None:
            year = datetime.date.today().year
        text = " ".join(w.text.strip() for w in sorted(line, key=lambda w: -w.x))
        return {"date": f"{year:04d}-{month:02d}-{day:02d}",
                "date_text": text[:60],
                "weekday": weekday}
    return None


def find_time_column(page: list[Word], rows_top: int, rows_bottom: int,
                     row_height: float, left_limit: int, page_width: int
                     ) -> tuple[tuple[int, int] | None, list[Word]]:
    """
    Find the appointment-time column on its own, before anything else claims it.

    This has to run before the name column is chosen. On one sheet the gap
    between the name and the time column is narrower than a column corridor, so
    the two merge and the name band swallows the times — after which no time
    can ever be found, because it's being searched for outside its own band.
    """
    hits = [w for w in page
            if parse_time(w.text) and w.x >= left_limit
            and rows_top - row_height <= w.y <= rows_bottom + row_height]
    if not hits:
        return None, []

    # keep only the dominant column, so a stray time elsewhere can't drag it
    centre = float(np.median([w.x + w.width / 2 for w in hits]))
    spread = max(float(np.median([w.width for w in hits])) * 1.5, row_height * 1.5)
    column = [w for w in hits if abs(w.x + w.width / 2 - centre) <= spread]
    if not column:
        return None, []

    x0 = max(2, int(min(w.x for w in column) - row_height * 0.4))
    x1 = min(page_width - 2, int(max(w.right for w in column) + row_height * 0.4))
    return (x0, x1), column


def find_global_time(page: list[Word], rows_top: int, row_height: float) -> str:
    """A sheet may state one time for everyone in a banner rather than in a
    column. Anything above the data rows counts as that kind of heading."""
    for w in sorted(page, key=lambda w: w.y):
        if w.y < rows_top + row_height:
            value = parse_time(w.text)
            if value:
                return value
    return ""


def find_date_column(page: list[Word], rows_top: int, rows_bottom: int,
                     row_height: float) -> list[tuple[float, str, float]]:
    """Some sheets carry a date per row instead of one banner for the sheet."""
    found: list[tuple[float, str, float]] = []
    for w in page:
        match = NUMERIC_DATE.match(w.text.strip())
        if not match or not (rows_top <= w.y <= rows_bottom):
            continue
        day, month, year = (int(v) for v in match.groups())
        if year < 100:
            year += 2000
        if 1 <= day <= 31 and 1 <= month <= 12:
            found.append((w.y, f"{year:04d}-{month:02d}-{day:02d}", w.conf))
    return sorted(found)


def read_time_column(source: np.ndarray, band: tuple[int, int], rows_top: int,
                     rows_bottom: int, row_height: float,
                     already: list[Word],
                     denoise: bool = False) -> list[tuple[float, str, float]]:
    """Re-read the time column with the charset pinned — the same treatment
    that makes the phone column reliable — and merge with what the page read
    already produced."""
    found = [(w.y, parse_time(w.text) or "", w.conf) for w in already]

    scale = float(np.clip(TARGET_DIGIT_PX / max(6.0, row_height * 0.5), 1.0, 3.0))
    crop = source[rows_top:rows_bottom, band[0]:band[1]]
    if crop.size:
        if denoise:
            crop = cv2.medianBlur(crop, 5)
        enlarged, applied = enlarge(remove_rules(crop), scale)
        try:
            for w in read_words(enlarged, psm=11, lang="eng",
                                whitelist="0123456789:."):
                value = parse_time(w.text)
                if value:
                    found.append((rows_top + w.y / applied, value, w.conf + 8))
        except pytesseract.TesseractError as exc:
            log.error("time column read failed: %s", exc)

    by_row: dict[int, tuple[float, str, float]] = {}
    for y, value, conf in found:
        if not value:
            continue
        key = round(y / (row_height * 0.5))
        if key not in by_row or conf > by_row[key][2]:
            by_row[key] = (y, value, conf)
    return sorted(by_row.values())


def align_column(anchor_ys: list[float], values: list[tuple[float, str, float]],
                 row_height: float) -> dict[int, tuple[float, str, float]]:
    """
    Match a column's values onto the anchor rows (the phone numbers).

    Absolute vertical position alone is not reliable across a photo. Measured on
    a real sheet: the time column sat a consistent 28px above the phone column
    while rows were only 43px apart, so nearest-match latched onto the row below
    and every time came out shifted by one. The cause is keystone — the screen
    photographed at a slight angle — which rotating the image cannot fix.

    Two defences. If the column has exactly one value per anchor row and covers
    the same vertical span, pair them by order and ignore position entirely.
    Otherwise measure the systematic offset and subtract it before matching, so
    a merged or partly-read column still lands on the right rows.
    """
    if not values or not anchor_ys:
        return {}, 0.0

    value_span = values[-1][0] - values[0][0]
    anchor_span = anchor_ys[-1] - anchor_ys[0]
    if len(values) == len(anchor_ys) and abs(value_span - anchor_span) <= row_height:
        return {i: values[i] for i in range(len(values))}, 0.0

    drift = float(np.median([
        v[0] - min(anchor_ys, key=lambda a: abs(a - v[0])) for v in values
    ]))

    matched: dict[int, tuple[float, str, float]] = {}
    for index, anchor in enumerate(anchor_ys):
        best, best_gap = None, row_height * 0.7
        for value in values:
            gap = abs((value[0] - drift) - anchor)
            if gap < best_gap:
                best, best_gap = value, gap
        if best:
            matched[index] = best
    return matched, drift


def value_for_row(y: float, values: list[tuple[float, str, float]],
                  row_height: float, row_count: int = 0) -> str:
    """
    Match a row to a value that may be printed once for a merged block.

    A merged cell prints its value once for the whole block it spans, so an
    exact vertical match often doesn't exist. When only one or two values were
    found the sheet is using a single merged cell for everything and the
    nearest one applies to every row. Otherwise the value carries down from the
    nearest one at or above the row, which is how a merged block behaves.
    """
    if not values:
        return ""
    nearest = min(values, key=lambda t: abs(t[0] - y))
    if abs(nearest[0] - y) <= row_height * 0.7:
        return nearest[1]
    if len(values) <= 2:
        return nearest[1]                      # one merged cell for the sheet
    # If the column carries a value for most rows it is a per-row column, not a
    # merged block. A row whose own value failed to read should come back empty
    # rather than silently inheriting the neighbouring row's date.
    if row_count and len(values) >= row_count * 0.6:
        return ""
    above = [t for t in values if t[0] <= y + row_height * 0.5]
    return (above[-1] if above else nearest)[1]


# --------------------------------------------------------------------------
# Manual column selection
# --------------------------------------------------------------------------

REGION_FIELDS = ("phone", "name", "date", "time")

# how much to grow each hand-drawn rectangle before cropping
REGION_PADDING = 0.14


def parse_regions(raw: str | None) -> dict[str, dict] | None:
    """
    Regions arrive as fractions of the image, not pixels:

        {"phone": {"cx":0.5,"cy":0.4,"w":0.12,"h":0.6,"angle":-1.5}, ...}

    Fractions because the browser shows the photo scaled down, and a selection
    made on a 380px-wide phone screen has to mean the same thing on the 2000px
    original. A field the user skipped is simply absent.
    """
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        log.warning("could not parse regions")
        return None
    if not isinstance(data, dict):
        return None

    clean: dict[str, dict] = {}
    for field in REGION_FIELDS:
        rect = data.get(field)
        if not isinstance(rect, dict):
            continue
        try:
            cx, cy = float(rect["cx"]), float(rect["cy"])
            w, h = float(rect["w"]), float(rect["h"])
            angle = float(rect.get("angle", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1) or w <= 0.004 or h <= 0.004:
            continue
        clean[field] = {"cx": cx, "cy": cy, "w": w, "h": h, "angle": angle}
    return clean or None


def crop_region(rotated: np.ndarray, matrix: np.ndarray, rect: dict,
                shape: tuple[int, int]) -> tuple[np.ndarray, int, int]:
    """Take one axis-aligned crop out of the already-rotated image, and report
    where it sits so word positions can be mapped back."""
    height, width = shape
    point = matrix @ np.array([rect["cx"] * width, rect["cy"] * height, 1.0])
    # A hand-drawn box tends to sit a few pixels inside the real column, and a
    # clipped leading digit fails silently - 12:30 reads as 02:30. Growing the
    # crop slightly costs nothing and recovers those edges.
    pad = 1.0 + REGION_PADDING
    half_w, half_h = rect["w"] * width * pad / 2, rect["h"] * height * pad / 2
    x0 = max(0, int(point[0] - half_w))
    x1 = min(width, int(point[0] + half_w))
    y0 = max(0, int(point[1] - half_h))
    y1 = min(height, int(point[1] + half_h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros((0, 0), np.uint8), 0, 0
    return rotated[y0:y1, x0:x1], x0, y0


def read_region(crop: np.ndarray, offset_y: int, lang: str, psm: int,
                whitelist: str | None, denoise: bool,
                clean_rules: bool = False) -> list[Word]:
    """
    Read one hand-marked column.

    The scale is chosen from the text itself: read once as-is, measure the
    letter height, and only enlarge if it falls short of what Tesseract wants.
    Enlarging text that is already big enough measurably hurts.
    """
    if crop.size == 0:
        return []
    working = cv2.medianBlur(crop, 5) if denoise else crop
    if clean_rules:
        working = remove_rules(working)

    try:
        words = read_words(working, psm=psm, lang=lang, whitelist=whitelist)
    except pytesseract.TesseractError as exc:
        log.error("region read failed: %s", exc)
        return []

    if words:
        letter_px = float(np.median([w.height for w in words]))
        if letter_px < TARGET_DIGIT_PX * 0.8:
            scale = float(np.clip(TARGET_DIGIT_PX / max(6.0, letter_px), 1.0, 3.0))
            enlarged, applied = enlarge(working, scale)
            try:
                bigger = read_words(enlarged, psm=psm, lang=lang, whitelist=whitelist)
            except pytesseract.TesseractError:
                bigger = []
            if len(bigger) > len(words):
                for w in bigger:
                    w.y = w.y / applied
                    w.x = int(w.x / applied)
                    w.width = int(w.width / applied)
                    w.height = int(w.height / applied)
                words = bigger

    for w in words:
        w.y += offset_y
    return words


def rows_from_region(words: list[Word], row_height: float,
                     parser=None) -> list[tuple[float, str, float]]:
    """Group a column's words into rows and turn each row into one value."""
    out: list[tuple[float, str, float]] = []
    for row in group_rows(words, tolerance=row_height * 0.45):
        if parser:
            value = None
            for w in row:                       # a value may be one token
                value = parser(w.text)
                if value:
                    out.append((row[0].y, value, w.conf))
                    break
            if not value:                       # or split across two
                joined = "".join(w.text for w in sorted(row, key=lambda w: w.x))
                value = parser(joined)
                if value:
                    out.append((row[0].y, value,
                                float(np.mean([w.conf for w in row]))))
        else:
            got = clean_name(row)
            if got:
                out.append((row[0].y, got[0], got[1]))
    return out


def extract_with_regions(source: np.ndarray, regions: dict[str, dict],
                         report=None) -> tuple[list[Contact], dict]:
    """
    Extract using columns the user marked by hand.

    This skips every piece of automatic layout work — the whole-page read, the
    column-corridor detection, the heading search, and the assumption that the
    time column sits to the right of the name. That assumption is why a sheet
    with time on the left or in the middle confused the automatic path; here
    there is nothing to assume, because the user pointed at it.

    It is also much faster: the expensive part of a normal scan is reading the
    entire photo at full resolution to find out where things are.
    """
    def step(percent: int, stage: str) -> None:
        if report:
            try:
                report(percent, stage)
            except Exception:
                log.debug("progress report failed", exc_info=True)

    started = time.monotonic()
    height, width = source.shape
    info: dict = {"width": width, "height": height, "mode": "manual",
                  "regions": sorted(regions)}

    # One rotation for the whole image, so every column ends up in the same
    # coordinate space and rows still line up across them.
    angles = [r["angle"] for r in regions.values()]
    angle = float(np.median(angles)) if angles else 0.0
    info["angle"] = round(angle, 2)
    if abs(angle) > 0.2:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -angle, 1.0)
        rotated = cv2.warpAffine(source, matrix, (width, height),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    else:
        matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        rotated = source

    step(12, "קורא מספרי טלפון")
    crop, _, offset = crop_region(rotated, matrix, regions["phone"], (height, width))
    phone_words = read_region(crop, offset, "eng", 11, DIGITS_ONLY, False)
    phones = rows_from_region(phone_words, 20.0, normalize_phone)

    if len(phones) < 2:
        # same moire fallback as the automatic path
        phone_words = read_region(crop, offset, "eng", 11, DIGITS_ONLY, True)
        phones = rows_from_region(phone_words, 20.0, normalize_phone)
        if phones:
            info["denoised"] = True

    if not phones:
        info["reason"] = "no phone numbers in the marked column"
        return [], info

    denoise = bool(info.get("denoised"))
    ys = sorted(y for y, _, _ in phones)
    row_height = float(np.median(np.diff(ys))) if len(ys) > 2 else 30.0
    row_height = max(row_height, 12.0)
    info.update({"row_height": round(row_height, 1), "phones_found": len(phones)})

    # re-group now that the true row pitch is known
    phones = rows_from_region(phone_words, row_height, normalize_phone)

    def read_field(field: str, lang: str, psm: int, whitelist: str | None,
                   parser=None, clean_rules: bool = False):
        """
        Read one marked column, deciding on denoising per column rather than
        for the sheet as a whole.

        Measured on a real photo: the phone column read cleanly untouched, so a
        sheet-wide flag left denoising off — but the time column on that same
        photo went from 3 unusable fragments to 5 readable values once the
        median filter was applied to it. Interference does not affect every
        column equally, so each one is judged on its own yield.
        """
        crop, _, offset = crop_region(rotated, matrix, regions[field], (height, width))
        best: list[tuple[float, str, float]] = []
        for use_denoise in (denoise, not denoise):
            words = read_region(crop, offset, lang, psm, whitelist, use_denoise,
                                clean_rules=clean_rules)
            if parser is None:
                words = [w for w in words if LETTERS.search(w.text)]
            found = rows_from_region(words, row_height, parser)
            if len(found) > len(best):
                best = found
            if len(best) >= len(phones):
                break                      # every row accounted for
        return best

    names: list[tuple[float, str, float]] = []
    if "name" in regions:
        step(48, "קורא שמות בעברית")
        names = read_field("name", NAME_LANG, 6, None, clean_rules=True)
        info["names_found"] = len(names)

    dates: list[tuple[float, str, float]] = []
    if "date" in regions:
        step(72, "קורא תאריכים")
        dates = read_field("date", "eng", 11, "0123456789/.-", parse_iso_date)
        info["dates_found"] = len(dates)

    times: list[tuple[float, str, float]] = []
    if "time" in regions:
        step(86, "קורא שעות")
        times = read_field("time", "eng", 11, "0123456789:.", parse_time)
        info["times_found"] = len(times)

    step(95, "מחבר שמות למספרים ולמועדים")
    phones = sorted(phones)
    anchor_ys = [y for y, _, _ in phones]

    name_map, name_drift = align_column(anchor_ys, names, row_height)
    time_map, time_drift = align_column(anchor_ys, times, row_height)
    date_map, date_drift = align_column(anchor_ys, dates, row_height)
    info["drift"] = {"name": round(name_drift, 1), "time": round(time_drift, 1),
                     "date": round(date_drift, 1)}

    contacts: dict[str, Contact] = {}
    for index, (y, phone, conf) in enumerate(phones):
        name, name_conf = "", 45.0
        if index in name_map:
            name, name_conf = name_map[index][1], name_map[index][2]

        # a merged cell prints once for a whole block, so fall back to the
        # carry-down rule when this row had no value of its own
        time_value = (time_map[index][1] if index in time_map
                      else value_for_row(y - time_drift, times, row_height, len(phones)))
        date_value = (date_map[index][1] if index in date_map
                      else value_for_row(y - date_drift, dates, row_height, len(phones)))

        confidence = int(round((conf + name_conf) / 2)) if name else int(conf)
        existing = contacts.get(phone)
        if existing is None or confidence > existing.confidence:
            contacts[phone] = Contact(name=name, phone=phone, confidence=confidence,
                                      time=time_value, date=date_value)

    info["seconds"] = round(time.monotonic() - started, 1)
    log.info("manual scan: %d contacts in %.1fs %s",
             len(contacts), info["seconds"], info["regions"])
    return list(contacts.values()), info


def parse_iso_date(text: str) -> str | None:
    match = NUMERIC_DATE.match((text or "").strip())
    if not match:
        return None
    day, month, year = (int(v) for v in match.groups())
    if year < 100:
        year += 2000
    # A dropped digit produces things like year 226. Better no date than a
    # wrong one, since a wrong date goes out in a WhatsApp message.
    if not (1900 <= year <= 2100):
        return None
    if 1 <= day <= 31 and 1 <= month <= 12:
        return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def read_name_column(source: np.ndarray, band: tuple[int, int],
                     top: int, bottom: int, scale: float,
                     denoise: bool = False) -> list[Word]:
    """
    One column, cropped and enlarged, read several ways.

    Gridline removal comes first because it decides everything here. Measured
    on a real sheet at 11px letters: with the rules removed, 42 words at
    confidence 72 and 19 of 20 rows named; without them, on the identical crop,
    7 words at confidence 19 and 4 rows.

    The reason is that this crop gets enlarged ~2.8x, and that enlarges the
    cell borders along with the text — a thin rule becomes a thick black stroke
    pressed against the letters beside it. Enlargement and rule removal only
    work as a pair; either one alone measured worse than doing nothing.

    A Hebrew-only character whitelist was also tried and made no difference at
    all, so it is not in the default path.
    """
    x0, x1 = band
    crop = source[top:bottom, x0:x1]
    if crop.size == 0:
        return []
    if denoise:
        crop = cv2.medianBlur(crop, 5)
    enlarged, applied = enlarge(crop, scale)

    labels = ([FORCED_VARIANT] if FORCED_VARIANT in NAME_VARIANTS
              else ["nolines/psm6", "plain/psm6", "sharp/psm6", "plain/psm11"])

    best: list[Word] = []
    best_score = (-1, 0.0)
    prepared: dict[str, np.ndarray] = {}
    for label in labels:
        mode, psm, whitelist = NAME_VARIANTS[label]
        if mode not in prepared:
            prepared[mode] = apply_prep(enlarged, mode)
        try:
            words = read_words(prepared[mode], psm=psm, lang=NAME_LANG,
                               whitelist=whitelist)
        except pytesseract.TesseractError as exc:
            log.error("name column read failed (%s): %s", label, exc)
            continue
        keep = [w for w in words if LETTERS.search(w.text)]
        score = (len(keep), float(np.mean([w.conf for w in keep])) if keep else 0.0)
        if score > best_score:
            best, best_score = keep, score
            log.info("  name variant %s: %d words, mean conf %.0f",
                     label, score[0], score[1])
        # The first variant wins on real sheets often enough that trying the
        # rest is usually wasted time. Only keep looking if this one is weak.
        if best_score[0] >= 8 and best_score[1] >= 60:
            break

    for w in best:
        w.x = int(x0 + w.x / applied)
        w.width = int(w.width / applied)
        w.y = top + w.y / applied
        w.height = int(w.height / applied)
    return best


def names_by_row(words: list[Word], row_height: float,
                 bonus: float = 0.0) -> dict[int, tuple[float, str, float]]:
    out: dict[int, tuple[float, str, float]] = {}
    for row in group_rows(words, tolerance=row_height * 0.45):
        cells = split_cells(row)
        if not cells:
            continue
        got = clean_name(cells[0])          # rightmost cell in the row
        if not got:
            continue
        name, conf = got
        key = round(row[0].y / (row_height * 0.5))
        if key not in out or conf + bonus > out[key][2]:
            out[key] = (row[0].y, name, conf + bonus)
    return out


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def load_image(data: bytes) -> np.ndarray:
    try:
        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("L")
    except Exception as exc:
        raise HTTPException(400, f"Could not read that image: {exc}") from exc
    gray = np.array(pil)
    if gray.shape[1] > MAX_SOURCE_WIDTH:
        f = MAX_SOURCE_WIDTH / gray.shape[1]
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return gray


def extract_contacts(source: np.ndarray,
                     report=None) -> tuple[list[Contact], dict]:
    """report(percent, stage) is called as each stage completes, so the client
    can show real progress instead of a timer-driven guess."""
    def step(percent: int, stage: str) -> None:
        if report:
            try:
                report(percent, stage)
            except Exception:            # never let reporting break extraction
                log.debug("progress report failed", exc_info=True)

    started = time.monotonic()
    H, W = source.shape
    info: dict = {"width": W, "height": H}

    # --- stage 1: locate the phone column ---------------------------------
    f = min(1.0, LOCATE_WIDTH / W)
    locate_img = (source if f == 1.0 else
                  cv2.resize(source, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
    step(8, "מאתר את הטבלה בתמונה")
    hits = locate_phones(locate_img)

    if len(hits) < 3:
        # A photo of an LCD can carry heavy moiré from the pixel grid, which
        # breaks a 10-digit number into fragments. A median filter removes that
        # interference without touching stroke shape.
        #
        # It runs only as a fallback because on a clean sheet it is destructive:
        # measured across three working photos it took 15, 25 and 25 located
        # cells down to 0. On the moiré sheet it took 1 up to 4.
        retry = locate_phones(cv2.medianBlur(locate_img, 5))
        log.info("locate pass found %d, moire retry found %d", len(hits), len(retry))
        if len(retry) > len(hits):
            hits = retry
            info["locate_mode"] = "median"

    step(26, "קורא מספרי טלפון")
    for w in hits:                                   # back to source coordinates
        w.x, w.width = int(w.x / f), int(w.width / f)
        w.y, w.height = w.y / f, int(w.height / f)

    info["located"] = len(hits)
    log.info("stage 1 located %d phone-shaped cells in %.1fs", len(hits),
             time.monotonic() - started)

    if len(hits) < 2:
        info["reason"] = "no phone column found"
        return [], info

    ys = sorted(w.y for w in hits)
    row_height = float(np.median(np.diff(ys))) if len(ys) > 2 else hits[0].height * 2
    row_height = max(row_height, hits[0].height * 1.2)

    # Pad generously. The wide pass routinely misses the first and last rows,
    # and if the crop stops at the last row it found, the high-resolution pass
    # can never recover them.
    pad = row_height * 3
    rows_top = max(0, int(min(ys) - pad))
    rows_bottom = min(H, int(max(ys) + pad))
    digit_scale = float(np.clip(TARGET_DIGIT_PX / max(6.0, row_height * 0.5), 1.0, 3.0))
    name_scale = float(np.clip(TARGET_NAME_PX / max(6.0, row_height * 0.5), 1.0, 4.0))
    band = phone_band(hits, W)
    letter_px = int(np.median([w.height for w in hits]))
    info.update({"row_height": round(row_height, 1), "phone_band": list(band),
                 "letter_px": letter_px, "rows_top": rows_top,
                 "rows_bottom": rows_bottom})
    if letter_px < 15:
        # below roughly this size Hebrew stops being recoverable, while the
        # digit whitelist keeps phones working - worth saying so explicitly
        info["warning"] = "text_too_small_for_names"
        log.warning("letters are only %dpx tall - Hebrew names will be unreliable", letter_px)

    # --- stage 2: read the phone column -----------------------------------
    # Neither pass dominates: on one test photo the wide pass found 25 rows and
    # the strip 8; on another the strip found 19 and the wide 15. So keep both
    # and let them vote per row. The strip gets a small bonus because when the
    # two disagree it has the resolution advantage.
    t = time.monotonic()
    moire = info.get("locate_mode") == "median"
    strip = read_phone_column(source, band, rows_top, rows_bottom, digit_scale,
                              denoise=moire)
    step(38, "קורא את הדף במלואו")
    log.info("stage 2 read %d phones from the column strip in %.1fs",
             len(strip), time.monotonic() - t)

    candidates = [(w.y, normalize_phone(w.text) or "", w.conf) for w in hits]
    candidates += [(y, phone, conf + 8) for y, phone, conf in strip]

    by_row: dict[int, tuple[float, str, float]] = {}
    for y, phone, conf in candidates:
        if not phone:
            continue
        key = round(y / (row_height * 0.5))
        if key not in by_row or conf > by_row[key][2]:
            by_row[key] = (y, phone, conf)
    phones = sorted(by_row.values())
    info["rows_matched"] = len(phones)

    if not phones:
        info["reason"] = "phone column unreadable"
        return [], info

    # --- stage 3: read the page and locate the name column -----------------
    names: dict[int, tuple[float, str, float]] = {}
    name_band = None
    page_words: list[Word] = []
    time_band: tuple[int, int] | None = None
    time_hits: list[Word] = []

    if time.monotonic() - started < TIME_BUDGET_SECONDS:
        t = time.monotonic()
        # the same interference that broke the digits also breaks Hebrew
        page_source = cv2.medianBlur(source, 5) if moire else source
        page, how, page_conf = read_page(page_source, TIME_BUDGET_SECONDS - (t - started))
        step(72, "מאתר את עמודת השמות")
        page_words = page          # unfiltered, so the date banner above the table survives

        # Claim the time column first. If the name column is chosen first it can
        # absorb the times when the corridor between them is narrow, and then
        # they can never be found.
        time_band, time_hits = find_time_column(page_words, rows_top, rows_bottom,
                                                row_height, band[1], W)
        info["time_band"] = list(time_band) if time_band else None

        # only Hebrew words to the right of the phone column, and clear of the
        # time column, can be the name
        page = [w for w in page
                if LETTERS.search(w.text) and w.x >= band[1] - row_height
                and (time_band is None or w.x + w.width / 2 < time_band[0])]

        anchor = band_from_header(page, row_height, W)
        if anchor:
            info["band_source"] = "header"
        column = choose_name_column(page, W, row_height, anchor)
        if column:
            pad = int(row_height * 0.5)
            name_band = (max(2, column[0] - pad), min(W - 2, column[1] + pad))
            info.setdefault("band_source", "columns")
        elif anchor:
            name_band = widen_to_content(anchor, page, row_height, W)
        else:
            info["band_source"] = "none"

        info["page_read"] = how
        info["page_conf"] = round(page_conf)
        # a readable transcript of what Tesseract saw, for the debug report
        transcript = []
        for row in group_rows(page_words, row_height * 0.45):
            transcript.append(" ".join(w.text for w in row))
        info["raw_text"] = "\n".join(transcript)[:4000]
        log.info("stage 3 read the page (%s): %d words, %d columns, band %s (%s) in %.1fs",
                 how, len(page), len(detect_columns(page, W, row_height)), name_band,
                 info.get("band_source"), time.monotonic() - t)

        names = (cells_in_column(page, name_band, row_height) if name_band
                 else names_by_row(page, row_height))
        info["names_from_page"] = len(names)

    # --- stage 4: read the name column as an isolated strip ----------------
    # This costs about two seconds and on a real sheet beat the whole-page read
    # 19 rows to 18 while being five times faster, so it always runs.
    #
    # The two sources are compared as sets rather than row by row. Row-by-row
    # confidence merging was wrong: the page read reports slightly higher
    # confidence, so it would win most rows individually even when the strip
    # read was the better result overall. Whichever names more rows becomes the
    # base, and the other only fills rows the base missed.
    if name_band and time.monotonic() - started < TIME_BUDGET_SECONDS:
        t = time.monotonic()
        step(80, "קורא שמות בעברית")
        column_words = read_name_column(source, name_band, rows_top, rows_bottom,
                                        name_scale, denoise=moire)
        strip_names = names_by_row(column_words, row_height)
        log.info("stage 4 strip read: %d words, %d rows named, in %.1fs",
                 len(column_words), len(strip_names), time.monotonic() - t)

        # Row count alone can't separate these — both sources name nearly every
        # row. What separates them is confidence: measured on one fixture the
        # page named 25 rows with 17 correct at confidence 65, while the strip
        # named 24 with 21 correct at confidence 90. So score each source by
        # rows x confidence, roughly "expected correct rows", and let the
        # winner be the base. The loser only fills rows the base missed.
        def source_score(rows: dict) -> float:
            if not rows:
                return 0.0
            return len(rows) * float(np.mean([v[2] for v in rows.values()]))

        page_score, strip_score = source_score(names), source_score(strip_names)
        pick = os.getenv("NAMES_SOURCE", "auto")
        if pick == "strip" or (pick == "auto" and strip_score >= page_score):
            base, filler, chosen = strip_names, names, "strip"
        else:
            base, filler, chosen = names, strip_names, "page"

        info["names_source"] = chosen
        log.info("  name source: page %.0f vs strip %.0f -> %s",
                 page_score, strip_score, chosen)

        merged = dict(base)
        for key, value in filler.items():
            if key not in merged and value[2] >= 45:
                merged[key] = value
        names = merged

    info["names_found"] = len(names)
    info["name_band"] = list(name_band) if name_band else None

    # --- date and time -----------------------------------------------------
    # The time column sits to the right of the name column on a right-to-left
    # sheet; anything left of that is a different column entirely.
    step(90, "מחלץ תאריכים ושעות")
    times: list[tuple[float, str, float]] = []
    dates: list[tuple[float, str, float]] = []
    global_time = ""
    if page_words:
        found_date = find_sheet_date(page_words, row_height)
        if found_date:
            info.update(found_date)

        # a date printed per row takes precedence over the sheet-wide banner
        dates = find_date_column(page_words, rows_top, rows_bottom, row_height)

        if time_band:
            times = read_time_column(source, time_band, rows_top, rows_bottom,
                                     row_height, time_hits, denoise=moire)
        if not times:
            # no column — the sheet may state a single time in a heading
            global_time = find_global_time(page_words, rows_top, row_height)

        info["times_found"] = len(times)
        info["dates_in_rows"] = len(dates)
        if global_time:
            info["global_time"] = global_time
        log.info("date %s, %d times in a column, %d dates in rows, heading time %r",
                 info.get("date", "not found"), len(times), len(dates), global_time)

    # --- pair by vertical position ----------------------------------------
    step(96, "מחבר שמות למספרים ולמועדים")
    name_rows = sorted(names.values())
    contacts: dict[str, Contact] = {}
    for y, phone, phone_conf in phones:
        name, name_conf = "", 40.0
        best_gap = row_height * 0.6
        for ny, candidate, conf in name_rows:
            gap = abs(ny - y)
            if gap < best_gap:
                name, name_conf, best_gap = candidate, conf, gap

        confidence = int(round((phone_conf + name_conf) / 2)) if name else 45
        existing = contacts.get(phone)
        if existing is None or confidence > existing.confidence:
            contacts[phone] = Contact(
                name=name, phone=phone, confidence=confidence,
                time=value_for_row(y, times, row_height) or global_time,
                date=value_for_row(y, dates, row_height) or info.get("date", ""))

    info["seconds"] = round(time.monotonic() - started, 1)
    return list(contacts.values()), info


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    try:
        langs = pytesseract.get_languages(config="")
    except Exception:
        langs = []
    return {
        "status": "ok",
        "tesseract": str(pytesseract.get_tesseract_version()),
        "hebrew_installed": "heb" in langs,
    }


def iso_to_dmy(iso: str) -> str:
    """2026-08-04 -> 04/08/2026.

    The consuming site parses dates with convertOcrDateToISO, which splits on
    the separator and reads day-month-year in that order. Handing it an ISO
    string would silently produce nonsense, so the old day-first format is
    what goes back over this endpoint.
    """
    try:
        year, month, day = iso.split("-")
        return f"{int(day):02d}/{int(month):02d}/{year}"
    except (ValueError, AttributeError):
        return ""


def pretty_phone(digits: str) -> str:
    return f"{digits[:3]}-{digits[3:]}" if len(digits) == 10 else digits


@app.post("/scan")
async def scan(file: UploadFile = File(...),
               regions: str | None = Form(None)):
    """
    Same work as /upload/, but streamed as NDJSON so the page can show real
    progress instead of a timer-driven guess.

    Each line is one JSON object: {"type":"progress"} as stages complete, then
    a single {"type":"done"} carrying the same payload /upload/ returns. The
    extraction is CPU-bound and synchronous, so it runs on a worker thread and
    pushes updates through a queue that the response generator drains.
    """
    data = await file.read()
    if not data:
        return JSONResponse(status_code=400,
                            content={"status": "error", "message": "לא התקבלה תמונה."})
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse(status_code=413,
                            content={"status": "error", "message": "התמונה גדולה מ-12MB."})

    updates: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            source = load_image(data)
            marked = parse_regions(regions)
            push = lambda pct, stage: updates.put(
                {"type": "progress", "percent": pct, "stage": stage})
            if marked and "phone" in marked:
                contacts, info = extract_with_regions(source, marked, report=push)
            else:
                contacts, info = extract_contacts(source, report=push)
            updates.put({"type": "done", **build_payload(contacts, info)})
        except HTTPException as exc:
            updates.put({"type": "error", "message": str(exc.detail)})
        except Exception as exc:                       # noqa: BLE001
            log.exception("scan failed")
            updates.put({"type": "error", "message": str(exc)[:200]})
        finally:
            updates.put(None)

    threading.Thread(target=work, daemon=True).start()

    async def stream():
        # an immediate first line so the browser opens the stream right away
        yield json.dumps({"type": "progress", "percent": 3,
                          "stage": "מקבל את התמונה"}, ensure_ascii=False) + "\n"
        while True:
            item = await asyncio.to_thread(updates.get)
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store",
                                      "X-Accel-Buffering": "no"})


@app.post("/upload/")
@app.post("/upload")
async def upload(file: UploadFile = File(...),
                 regions: str | None = Form(None)) -> dict:
    """
    Compatibility endpoint for the interview-scheduling site.

    That site already posts here, so rather than editing a working app this
    endpoint returns exactly the shape it expects: a "file" field on the way
    in, status/data/debug on the way out, dates day-first, and "-" rather than
    an empty string for anything that wasn't found. The debug block carries the
    keys its console report reads, so nothing there throws.
    """
    data = await file.read()
    if not data:
        return JSONResponse(status_code=400,
                            content={"status": "error", "message": "לא התקבלה תמונה."})
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse(status_code=413,
                            content={"status": "error", "message": "התמונה גדולה מ-12MB."})

    try:
        source = load_image(data)
        marked = parse_regions(regions)
        if marked and "phone" in marked:
            contacts, info = extract_with_regions(source, marked)
        else:
            contacts, info = extract_contacts(source)
    except HTTPException as exc:
        return JSONResponse(status_code=400,
                            content={"status": "error", "message": str(exc.detail)})
    except Exception as exc:                       # noqa: BLE001
        log.exception("upload failed")
        return JSONResponse(status_code=500,
                            content={"status": "error", "message": str(exc)[:200]})

    payload = build_payload(contacts, info)
    rows = payload["data"]
    log.info("upload: returned %d rows to the scheduling site", len(rows))
    return payload


def build_payload(contacts: list[Contact], info: dict) -> dict:
    """The response body shared by /upload/ and /scan."""
    sheet_date = info.get("date", "")
    rows, lines = [], []
    for index, c in enumerate(contacts):
        date_value = iso_to_dmy(c.date or sheet_date)
        rows.append({
            "name": c.name or "-",
            "phone": pretty_phone(c.phone) or "-",
            "date": date_value or "-",
            "time": c.time or "-",
            # not read by the site today, but it lets a row be held back for
            # review instead of being messaged directly
            "confidence": c.confidence,
        })
        lines.append({
            "line_number": index + 1,
            "action": "data_extraction",
            "raw_line": f"{c.name} | {c.phone} | {c.date or sheet_date} | {c.time}",
            "cells_detected": [c.name, c.phone, date_value, c.time],
            "selected_name_cell": c.name,
            "cleaned_name": c.name,
            "phone_matched": c.phone,
            "date_matched": date_value,
            "time_matched": c.time,
        })

    return {
        "status": "success",
        "data": rows,
        "debug": {
            "raw_ocr_output": info.get("raw_text", ""),
            "detected_name_index": info.get("name_band", [-1])[0] if info.get("name_band") else -1,
            "lines_processing": lines,
            "extractor": info,
        },
    }

    log.info("upload: returned %d rows to the scheduling site", len(rows))
    return payload


@app.post("/diagnose")
async def diagnose(image: UploadFile = File(...)) -> dict:
    """
    Run every name-reading variant over one image and report what each produced.

    This exists because the name column is the one part that can't be tuned
    without Hebrew traineddata to test against. Rather than guessing, run the
    sweep where Hebrew is actually installed — here — and read the numbers off.
    Nothing leaves the server.
    """
    data = await image.read()
    if not data:
        raise HTTPException(400, "No image was uploaded.")

    source = load_image(data)
    contacts, info = extract_contacts(source)
    band = info.get("name_band")
    if not band:
        return {"error": "the name column was not located", "debug": info}

    row_height = info["row_height"]
    scale = float(np.clip(TARGET_NAME_PX / max(6.0, row_height * 0.5), 1.0, 4.0))
    crop = source[info["rows_top"]:info["rows_bottom"], band[0]:band[1]]
    enlarged, applied = enlarge(crop, scale)

    results = []
    started = time.monotonic()
    page, how, _ = read_page(source, 60.0)
    page = [w for w in page if w.x >= info["phone_band"][1] - row_height]
    page_names = [g[0] for g in
                  (clean_name(r) for r in group_rows(page, row_height * 0.45)) if g]
    results.append({
        "variant": f"whole page, untouched ({how})",
        "words": len(page),
        "rows_with_a_name": len(cells_in_column(page, band, row_height)),
        "mean_conf": round(float(np.mean([w.conf for w in page])), 1) if page else 0,
        "seconds": round(time.monotonic() - started, 1),
        "sample": page_names[:6],
    })

    prepared: dict[str, np.ndarray] = {}
    for label, (mode, psm, whitelist) in NAME_VARIANTS.items():
        if mode not in prepared:
            prepared[mode] = apply_prep(enlarged, mode)
        started = time.monotonic()
        try:
            words = read_words(prepared[mode], psm=psm, lang=NAME_LANG,
                               whitelist=whitelist)
        except pytesseract.TesseractError as exc:
            results.append({"variant": label, "error": str(exc)[:120]})
            continue
        keep = [w for w in words if LETTERS.search(w.text)]
        rows = group_rows(keep, tolerance=row_height * applied * 0.45)
        names = [got[0] for got in (clean_name(r) for r in rows) if got]
        results.append({
            "variant": label,
            "words": len(keep),
            "rows_with_a_name": len(names),
            "mean_conf": round(float(np.mean([w.conf for w in keep])), 1) if keep else 0,
            "seconds": round(time.monotonic() - started, 1),
            "sample": names[:6],
        })

    results.sort(key=lambda r: (-r.get("rows_with_a_name", 0), -r.get("mean_conf", 0)))
    return {
        "phones_found": len(contacts),
        "letter_px": info.get("letter_px"),
        "name_band": band,
        "scale_applied": round(applied, 2),
        "hint": "the variant at the top read the most rows; set NAME_VARIANT to it",
        "variants": results,
    }


@app.post("/extract")
async def extract(image: UploadFile = File(...)) -> dict:
    data = await image.read()
    if not data:
        raise HTTPException(400, "No image was uploaded.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "That image is larger than 12 MB.")

    started = time.monotonic()
    source = load_image(data)
    contacts, info = extract_contacts(source)
    seconds = round(time.monotonic() - started, 1)
    log.info("extracted %d contacts in %.1fs %s", len(contacts), seconds, info)

    return {
        "date": info.get("date", ""),
        "date_text": info.get("date_text", ""),
        "contacts": [
            {"name": c.name, "phone": c.phone, "time": c.time,
             "date": c.date, "confidence": c.confidence}
            for c in contacts
        ],
        "count": len(contacts),
        "seconds": seconds,
        "debug": info,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))