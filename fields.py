"""
Field logic: what a cell's text *is* (phone, date, time, name), and which column holds which.

Columns are typed by their content, not their header and not their position: the column where
most cells parse as an Israeli mobile number is the phone column, wherever it sits. Headers are
a second vote. Unrelated columns (unit, role, status, notes...) simply never win.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

HEB = re.compile(r"[א-ת]")
BIDI = re.compile(r"[‎‏‪-‮⁦-⁩]")
LOOKALIKE = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "l": "1", "I": "1", "|": "1", "i": "1",
                           "!": "1", "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2", "G": "6", "b": "6",
                           "g": "9", "q": "9", "T": "7", "ס": "0", "ו": "1", "ן": "1"})

NAME_HEADERS = ("שם", "שמות", "מוזמן", "מתוחקר", "מועמד", "נבחן", "name")
FIRST_HEADERS = ("פרטי",)
LAST_HEADERS = ("משפחה",)
PHONE_HEADERS = ("טלפון", "נייד", "פלאפון", "סלולרי", "טל", "מספר", "phone", "mobile")
DATE_HEADERS = ("תאריך", "מועד", "יום", "date")
TIME_HEADERS = ("שעה", "שעת", "זמן", "time")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", BIDI.sub("", text or ""))
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------------ phone

def _digitish(token: str) -> str:
    """Repair letter/digit look-alikes inside a token that is mostly digits."""
    core = re.sub(r"[\s\-().+]", "", token)
    if not core:
        return token
    digits = sum(ch.isdigit() for ch in core)
    if digits >= 0.7 * len(core):
        return token.translate(LOOKALIKE)
    return token


def parse_phone(text: str):
    """
    An Israeli mobile number in any usual form -> ('05XXXXXXXX', repaired?), else (None, False).
    Handles 050-1234567, 050 123 4567, 0501234567, +972 50-123-4567, and 501234567
    (Excel drops the leading zero when the column is formatted as a number).
    """
    t = clean(text)
    fixed = " ".join(_digitish(tok) for tok in t.split(" "))
    # a misread leading zero: "550-6855297" is 050-6855297 with its 0 read as another digit
    fixed = re.sub(r"(?<!\d)[1-9](5\d[\s\-.]?\d{3}[\s\-.]?\d{4})(?!\d)", r"0\1", fixed)
    repaired = fixed != t
    # join digit groups split by separators
    # every starting point (a lookahead): a rejected false start must not hide the real number
    for m in re.finditer(r"(?=((?:\+?972|0)?[\s\-.()]*5(?:[\s\-.()]*\d){8}))", fixed):
        d = re.sub(r"\D", "", m.group(1))
        if d.startswith("972"):
            d = "0" + d[3:]
        elif not d.startswith("0"):
            d = "0" + d
        if len(d) == 10 and d.startswith("05"):
            # reject the middle of a longer number
            s, e = m.start(1), m.end(1)
            before = fixed[s - 1] if s > 0 else " "
            after = fixed[e] if e < len(fixed) else " "
            if before.isdigit() or after.isdigit():
                continue
            return d, repaired
    return None, False


# ------------------------------------------------------------------ date / time

def parse_date(text: str):
    t = clean(text).translate(LOOKALIKE)
    m = re.search(r"(?<!\d)(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{2}|\d{4})(?!\d)", t)
    if not m:
        return None
    d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
    if len(y) == 2:
        y = "20" + y
    if not (1 <= d <= 31 and 1 <= mo <= 12 and 2000 <= int(y) <= 2100):
        return None
    return f"{d:02d}/{mo:02d}/{y}"


def parse_time(text: str):
    t = clean(text).translate(LOOKALIKE)
    m = re.search(r"(?<![\d/.])([01]?\d|2[0-3])\s*[:.]\s*([0-5]\d)(?::[0-5]\d)?(?![\d/])", t)
    if not m:
        return None
    # a date like 12.10.2027 must not count as 12:10
    if re.search(r"\d{1,2}[.]\d{1,2}[.]\d{2,4}", t) and ":" not in t:
        return None
    return f"{int(m.group(1)):02d}:{m.group(2)}"


# ------------------------------------------------------------------ names

def clean_name(text: str) -> str:
    """Keep Hebrew words (with their geresh, gershayim and hyphens); drop digits, Latin and stray marks."""
    t = clean(text)
    t = t.replace("׳", "'").replace("״", '"')
    words = []
    for w in t.split(" "):
        w = re.sub(r"[^א-ת'\"\-]", "", w).strip("-'\"")
        if HEB.search(w):
            words.append(w)
    return " ".join(words)


def _drop_numbers(text: str) -> str:
    """Whole number groups (an ID, a personal number, a row number) beside a name are another
    column that ran into this one, not part of the name."""
    return " ".join(tok for tok in clean(text).split(" ") if not re.fullmatch(r"[\d\-/.:]+", tok))


def name_score(text: str) -> float:
    """How much a cell looks like a person's name: 0..1."""
    t = _drop_numbers(text)
    if not t:
        return 0.0
    letters = len(HEB.findall(t))
    if letters < 2:
        return 0.0
    digits = sum(ch.isdigit() for ch in t)
    words = clean_name(t).split()
    if not words:
        return 0.0
    s = 1.0
    if digits > 3:
        s *= 0.2                  # a leading row number (1-3 digits) is fine
    if len(words) > 4:
        s *= 0.3
    if any(len(w.strip("'\"-")) == 1 for w in words):
        s *= 0.6
    if letters > 30:
        s *= 0.3
    return s


def header_hit(text: str, keys) -> bool:
    t = clean(text).lower()
    return any(k in t for k in keys)


# ------------------------------------------------------------------ the table

def _uniqueness(values) -> float:
    vals = [v for v in values if v]
    if len(vals) < 2:
        return 1.0
    return len(set(vals)) / len(vals)


def interpret(grid: dict, n_rows: int, n_cols: int, conf: dict) -> dict:
    """
    grid[(r, c)] -> text, conf[(r, c)] -> 0..100. Columns are numbered right to left.
    Returns the chosen columns, the header row, and one record per person.
    """
    text = lambda r, c: grid.get((r, c), "")

    # 1. phones decide which rows are people
    phone_at = {}
    for (r, c), t in grid.items():
        p, rep = parse_phone(t)
        if p:
            phone_at[(r, c)] = (p, rep)
    col_phone_count = Counter(c for (_, c) in phone_at)
    if not col_phone_count:
        return {"columns": {}, "header_row": None, "records": [], "reason": "no phone numbers found"}
    phone_col, _ = col_phone_count.most_common(1)[0]
    # a slightly tilted photo can push a row's phone one column over: take it from a neighbour
    for r in sorted({r for (r, _) in phone_at}):
        if (r, phone_col) not in phone_at:
            for c in (phone_col - 1, phone_col + 1):
                if (r, c) in phone_at:
                    phone_at[(r, phone_col)] = phone_at[(r, c)]
                    conf[(r, phone_col)] = min(conf.get((r, c), 0), 80)
                    break
    phone_rows = sorted(r for (r, c) in phone_at if c == phone_col)
    first, last = phone_rows[0], phone_rows[-1]

    # 2. header row: just above the first person, the row with the most header words
    header_row = None
    best_hits = 0
    for r in range(max(0, first - 3), first):
        hits = sum(header_hit(text(r, c), NAME_HEADERS + PHONE_HEADERS + DATE_HEADERS + TIME_HEADERS)
                   for c in range(n_cols))
        if hits > best_hits:
            header_row, best_hits = r, hits
    header = (lambda c: text(header_row, c)) if header_row is not None else (lambda c: "")

    # data rows: from the first to the last phone, minus the header
    rows = [r for r in range(first, last + 1) if r != header_row]
    # a row inside the block counts if it has any ink at all in the phone or a name-like cell
    n = max(1, len(phone_rows))

    # 3. date and time columns: most parsable cells among the data rows
    def best_col(parser, header_keys, min_share=0.3):
        scores = {}
        for c in range(n_cols):
            hits = sum(1 for r in phone_rows if parser(text(r, c)))
            share = hits / n
            if header_keys and header_hit(header(c), header_keys):
                share += 0.25
            scores[c] = share
        if not scores:
            return None, scores
        c = max(scores, key=scores.get)
        return (c if scores[c] >= min_share else None), scores

    date_col, date_scores = best_col(parse_date, DATE_HEADERS)
    time_col, time_scores = best_col(parse_time, TIME_HEADERS)

    # a date or time cut in two by a false column boundary: read the two cells as one
    # (columns are numbered right to left, so on screen c+1 is the left part)
    pair_date = pair_time = None
    def joined(r, c, sep):
        return f"{text(r, c + 1)}{sep}{text(r, c)}".strip()
    if date_col is None or date_scores.get(date_col, 0) < 0.6:
        for c in range(n_cols - 1):
            hits = sum(1 for r in phone_rows if parse_date(joined(r, c, "")) or parse_date(joined(r, c, "/")))
            if hits / n >= 0.6 and hits / n > date_scores.get(date_col, 0) if date_col is not None else hits / n >= 0.6:
                pair_date, date_col = c, None
                break
    if time_col is None or time_scores.get(time_col, 0) < 0.6:
        for c in range(n_cols - 1):
            hits = sum(1 for r in phone_rows if parse_time(joined(r, c, ":")))
            if hits / n >= 0.6:
                pair_time, time_col = c, None
                break

    # 4. name column(s): name-like, unique per person (status/unit/role repeat), header as a vote
    name_scores = {}
    for c in range(n_cols):
        vals = [text(r, c) for r in phone_rows]
        like = sum(name_score(v) for v in vals) / n
        if like < 0.2:
            continue
        uniq = _uniqueness([clean_name(v) for v in vals])
        words = [len(clean_name(v).split()) for v in vals if clean_name(v)]
        avg_words = sum(words) / max(1, len(words))
        s = like * (0.35 + 0.65 * uniq)
        if 1.6 <= avg_words <= 3.2:
            s *= 1.15
        h = header(c)
        named = header_hit(h, NAME_HEADERS + FIRST_HEADERS + LAST_HEADERS)
        if named:
            s += 0.35
        elif len(phone_rows) >= 5 and uniq < 0.75:
            # repeated values (unit, role, status) are not names; a cropped-off name column
            # must not be replaced by one of those
            s *= 0.4
        if header_hit(h, PHONE_HEADERS + DATE_HEADERS + TIME_HEADERS) and not header_hit(h, NAME_HEADERS):
            s -= 0.5
        name_scores[c] = round(s, 3)
    name_cols = []
    if name_scores:
        top = max(name_scores, key=name_scores.get)
        if name_scores[top] >= 0.3:
            name_cols = [top]
            # separate first-name and last-name columns: join them
            h = header(top)
            for nb in (top - 1, top + 1):
                if nb not in name_scores:
                    continue
                hn = header(nb)
                split_by_header = (header_hit(h, FIRST_HEADERS) and header_hit(hn, LAST_HEADERS)) or \
                                  (header_hit(h, LAST_HEADERS) and header_hit(hn, FIRST_HEADERS))
                vals_top = [clean_name(text(r, top)) for r in phone_rows]
                vals_nb = [clean_name(text(r, nb)) for r in phone_rows]
                single = lambda vs: sum(1 for v in vs if v and len(v.split()) == 1) >= 0.7 * n
                pairs = [f"{a} {b}" for a, b in zip(vals_top, vals_nb) if a and b]
                # first name and last name in two columns: both mostly one word, and together unique
                if split_by_header or (single(vals_top) and single(vals_nb) and len(pairs) >= 0.7 * n
                                       and _uniqueness(pairs) >= 0.9):
                    name_cols = [top, nb]
                    break
            if len(name_cols) == 2:
                a, b = name_cols
                # first name first: by header if there is one, else the right-hand column (RTL).
                # A merged header cell ("שם פרטי שם משפחה") names both, so it decides nothing.
                fa, fb = header_hit(header(a), FIRST_HEADERS), header_hit(header(b), FIRST_HEADERS)
                la, lb = header_hit(header(a), LAST_HEADERS), header_hit(header(b), LAST_HEADERS)
                if fb and not fa or la and not lb and not fa:
                    name_cols = [b, a]
                elif not (fa and not la):
                    name_cols = sorted(name_cols)          # smaller index = further right

    # a date or time column the header announces but nothing could be read from: flag every row,
    # rather than letting the site quietly fill in its general date and time
    header_has_date = header_row is not None and any(header_hit(header(c), DATE_HEADERS) for c in range(n_cols))
    header_has_time = header_row is not None and any(header_hit(header(c), TIME_HEADERS) for c in range(n_cols))
    date_expected = date_col is not None or pair_date is not None or header_has_date
    time_expected = time_col is not None or pair_time is not None or header_has_time

    # 5. one record per row in the block
    records = []
    seen = set()
    for r in rows:
        phone, rep = phone_at.get((r, phone_col), (None, False))
        name = " ".join(clean_name(text(r, c)) for c in name_cols).strip()
        if not phone and not name:
            continue
        if not phone and name_cols and name_score(text(r, name_cols[0])) < 0.5:
            continue
        if phone and phone in seen:
            continue
        if phone:
            seen.add(phone)
        if pair_date is not None:
            date = parse_date(joined(r, pair_date, "")) or parse_date(joined(r, pair_date, "/"))
        else:
            date = parse_date(text(r, date_col)) if date_col is not None else None
        if pair_time is not None:
            time = parse_time(joined(r, pair_time, ":"))
        else:
            time = parse_time(text(r, time_col)) if time_col is not None else None
        # two cells merged in this row (no gap between them): look one column over
        if date is None and date_col is not None:
            for c in (date_col - 1, date_col + 1):
                date = parse_date(text(r, c))
                if date:
                    break
        if time is None and time_col is not None:
            for c in (time_col - 1, time_col + 1):
                time = parse_time(text(r, c))
                if time:
                    break
        flags = []
        pc = conf.get((r, phone_col), 0)
        if not phone:
            flags.append("phone")
        elif rep or pc < 80:
            flags.append("phone")
        # names are a convenience for the list on screen (the WhatsApp message does not use them),
        # so a doubtful name never marks a row for review: only phone, date and time do
        if date_expected and not date:
            flags.append("date")
        if time_expected and not time:
            flags.append("time")
        used = [date_col, time_col]
        for pc_ in (pair_date, pair_time):
            if pc_ is not None:
                used += [pc_, pc_ + 1]
        confs = [pc] + [conf.get((r, c), 0) for c in used if c is not None and (r, c) in conf]
        confidence = min(confs)
        if flags:
            confidence = min(confidence, 60)
        raw_date = ""
        if pair_date is not None:
            raw_date = joined(r, pair_date, "")
        elif date_col is not None:
            raw_date = text(r, date_col)
        records.append({
            "_raw_date": clean(raw_date).translate(LOOKALIKE),
            "row": r, "name": name, "phone": phone or "", "date": date or "", "time": time or "",
            "confidence": int(round(confidence)), "flags": flags,
        })
    # no date (or time) found for anyone: the sheet does not carry one per person (it may sit in a
    # title row). Nothing to flag: the site's general date and time fill in.
    for field in ("date", "time"):
        if records and not any(r[field] for r in records):
            for r in records:
                if field in r["flags"]:
                    r["flags"].remove(field)
    _consensus_dates(records)
    _sanity(records)
    for r in records:
        r.pop("_raw_date", None)
        if not r["flags"] and r["confidence"] <= 60:
            r["confidence"] = max(r["confidence"], 80)
    return {
        "columns": {"phone": phone_col, "name": name_cols, "date": date_col, "time": time_col,
                    "date_pair": pair_date, "time_pair": pair_time},
        "header_row": header_row,
        "scores": {"name": name_scores,
                   "date": {k: round(v, 2) for k, v in date_scores.items() if v > 0},
                   "time": {k: round(v, 2) for k, v in time_scores.items() if v > 0},
                   "phone": dict(col_phone_count)},
        "records": records,
    }


def _sanity(records: list) -> None:
    """
    Plausibility checks that catch a misread digit the readers were sure about:
    a year unlike the rest of the list, a meeting date already past, a time outside the working day.
    """
    import datetime as dt
    years = Counter(r["date"][-4:] for r in records if r["date"])
    common_year = years.most_common(1)[0][0] if years else None
    today = dt.date.today()

    def parsed(s):
        try:
            d, m, y = (int(x) for x in s.split("/"))
            return dt.date(y, m, d)
        except ValueError:
            return None
    dated = [parsed(r["date"]) for r in records if r["date"]]
    past_share = sum(1 for d in dated if d and d < today - dt.timedelta(days=2)) / max(1, len(dated))
    for r in records:
        bad_date = False
        if r["date"]:
            d, m, y = (int(x) for x in r["date"].split("/"))
            try:
                when = dt.date(y, m, d)
            except ValueError:
                when = None
            if when is None or (common_year and r["date"][-4:] != common_year and years[common_year] >= 3):
                bad_date = True
            elif when < today - dt.timedelta(days=2) and past_share < 0.5:
                bad_date = True          # one past date in an upcoming list: likely a misread
        if bad_date and "date" not in r["flags"]:
            r["flags"].append("date")
        if r["time"]:
            h = int(r["time"][:2])
            if not 6 <= h <= 22 and "time" not in r["flags"]:
                r["flags"].append("time")
        if r["flags"]:
            r["confidence"] = min(r["confidence"], 60)


def _distance(a: str, b: str) -> int:
    """Edit distance (insert, delete, substitute)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _consensus_dates(records: list) -> None:
    """
    Many lists give most people the same date. A date one or two characters away from that shared
    date is most likely a misread of it: flag it. When the cell could not be read as a date at all
    but is that close, suggest the shared date - still flagged, so a person confirms it.
    A clearly different date is left alone.
    """
    dates = Counter(r["date"] for r in records if r["date"])
    if not dates:
        return
    common, count = dates.most_common(1)[0]
    if count < max(3, 0.6 * len(records)):
        return
    for r in records:
        if r["date"] == common:
            continue
        if r["date"]:
            if _distance(r["date"], common) <= 2 and "date" not in r["flags"]:
                r["flags"].append("date")
        else:
            raw = re.sub(r"[^0-9/.\-]", "", r.get("_raw_date", ""))
            if raw and _distance(raw, common) <= 3:
                r["date"] = common
                if "date" not in r["flags"]:
                    r["flags"].append("date")
