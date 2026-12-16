"""The whole scan: photo bytes -> people. Reports progress through a callback."""
from __future__ import annotations

import time

import geometry
import reading
import fields


def _attempt(data: bytes, progress, keystone: bool) -> tuple:
    t0 = time.time()
    timings = {}
    progress(5, "פותח את התמונה")
    table = geometry.analyze(data, progress, keystone=keystone)
    timings["geometry"] = round(time.time() - t0, 2)

    keys = sorted(table.cells)
    crops = [geometry.crop(table, table.cells[k]) for k in keys]
    progress(30, f"קורא {len(crops)} תאים")

    def step(done, total):
        progress(30 + int(50 * min(done, total) / max(1, total)), f"קורא תאים ({min(done, total)}/{total})")

    t1 = time.time()
    readings = reading.read_cells(crops, step)
    timings["reading"] = round(time.time() - t1, 2)
    del crops

    grid = {k: fields.clean(r.text) for k, r in zip(keys, readings)}
    conf = {k: r.conf for k, r in zip(keys, readings)}
    engines = {k: r.engine for k, r in zip(keys, readings)}

    progress(82, "מזהה עמודות של שם, טלפון, תאריך ושעה")
    result = fields.interpret(grid, len(table.rows), len(table.cols), conf)

    # second opinions, only where they matter: unsure cells in the chosen columns of real rows
    cols = result["columns"]
    wanted = []
    for rec in result["records"]:
        r = rec["row"]
        for kind, cs in (("phone", [cols.get("phone")]), ("date", [cols.get("date")]), ("time", [cols.get("time")])):
            for c in cs:
                if c is None or (r, c) not in table.cells:
                    continue
                if conf.get((r, c), 0) < reading.UNSURE or kind in rec["flags"]:
                    wanted.append((conf.get((r, c), 0), r, c, kind))
    wanted.sort()
    wanted = wanted[:reading.MAX_FALLBACKS]
    t2 = time.time()
    for i, (_, r, c, kind) in enumerate(wanted):
        progress(86 + int(8 * i / max(1, len(wanted))), "בודק שוב תאים לא ודאיים")
        alt = reading.second_opinion(geometry.crop(table, table.cells[(r, c)]), kind)
        alt_text = fields.clean(alt.text)
        if not alt_text:
            continue
        old = grid.get((r, c), "")
        parse = {"phone": lambda t: fields.parse_phone(t)[0], "date": fields.parse_date,
                 "time": fields.parse_time, "name": lambda t: fields.clean_name(t) or None}[kind]
        a_val, o_val = parse(alt_text), parse(old)
        if a_val and o_val and a_val == o_val:
            conf[(r, c)] = max(conf.get((r, c), 0), 90)        # two readers agree
        elif a_val and (not o_val or alt.conf > conf.get((r, c), 0)):
            grid[(r, c)] = alt_text
            conf[(r, c)] = min(alt.conf, 75)                     # one reader only: keep it flagged
            engines[(r, c)] = alt.engine
        elif a_val and o_val and a_val != o_val:
            conf[(r, c)] = min(conf.get((r, c), 0), 60)          # readers disagree: flag
    timings["second_opinions"] = round(time.time() - t2, 2)
    timings["second_opinion_cells"] = len(wanted)
    if wanted:
        result = fields.interpret(grid, len(table.rows), len(table.cols), conf)
    pcol = result["columns"].get("phone")

    return table, result, grid, conf, engines, keys, timings, t0


def _quality(result: dict) -> float:
    recs = result["records"]
    with_phone = sum(1 for r in recs if r["phone"])
    clean_rows = sum(1 for r in recs if not r["flags"])
    return with_phone + clean_rows + (3 if result["columns"].get("name") else 0)


def _looks_poor(result: dict) -> bool:
    recs = result["records"]
    if len(recs) < 3 or not result["columns"].get("name"):
        return True
    flagged = sum(1 for r in recs if r["flags"])
    return flagged > 0.2 * len(recs)


def scan(data: bytes, progress=lambda percent, stage: None) -> dict:
    """
    First the plain way. Only if the result looks poor (few people, many doubtful rows, no name
    column) is the photo flattened again from the sheet's own gridlines (a photo taken at an
    angle with the monitor's edges out of view) and the better of the two kept.
    """
    best = _attempt(data, progress, keystone=False)
    if _looks_poor(best[1]):
        progress(60, "הצילום בזווית: מיישר לפי קווי הטבלה ומנסה שוב")
        second = _attempt(data, lambda pc, st: progress(60 + int(pc * 0.35), st), keystone=True)
        if _quality(second[1]) > _quality(best[1]):
            best = second
    table, result, grid, conf, engines, keys, timings, t0 = best
    pcol = result["columns"].get("phone")

    timings["total"] = round(time.time() - t0, 2)
    progress(96, "מסדר את התוצאות")

    names = {v: k for k, vs in (("phone", [pcol]), ("name", result["columns"].get("name") or []),
                               ("date", [result["columns"].get("date")]), ("time", [result["columns"].get("time")]))
             for v in vs if v is not None}
    lines = []
    for r in range(len(table.rows)):
        cells = {c: grid[(r, c)] for c in range(len(table.cols)) if grid.get((r, c))}
        if not cells:
            continue
        rec = next((x for x in result["records"] if x["row"] == r), None)
        lines.append({
            "line_number": r,
            "raw_line": " | ".join(cells[c] for c in sorted(cells)),
            "cells_detected": {f"{c}{'=' + names[c] if c in names else ''}": f"{cells[c]} ({conf[(r, c)]:.0f}, {engines[(r, c)]})"
                               for c in sorted(cells)},
            "cleaned_name": rec["name"] if rec else "",
            "phone_matched": rec["phone"] if rec else None,
            "date_matched": rec["date"] if rec else None,
            "time_matched": rec["time"] if rec else None,
        })
    data_out = [{"name": r["name"] or "-", "phone": r["phone"] or "-", "date": r["date"] or "-",
                 "time": r["time"] or "-", "confidence": r["confidence"], "flags": r["flags"]}
                for r in result["records"]]
    return {
        "status": "success",
        "data": data_out,
        "debug": {
            "raw_ocr_output": "\n".join(l["raw_line"] for l in lines),
            "extractor": {"method": table.method, "notes": table.notes, "rows": len(table.rows),
                          "cols": len(table.cols), "cells": len(keys), "columns": result["columns"],
                          "header_row": result["header_row"], "scores": result.get("scores"),
                          "reason": result.get("reason"), "timings": timings,
                          "engines": dict(__import__("collections").Counter(engines.values()))},
            "lines_processing": lines,
        },
    }
