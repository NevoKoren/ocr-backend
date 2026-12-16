"""
OCR server for ניהול תחקירים — reads a phone photo of an Excel table on a screen and returns,
per person, the phone number, the meeting date and time, and the name when it can.

Everything runs here: OpenCV for geometry, HeOCR's line reader (ONNX) and Tesseract for text.
No image or result leaves this server, and nothing is stored: the photo lives in memory only for
the length of one request.

Endpoints (unchanged from the previous server, so the site keeps working):
  GET  /health   -> {"status": "ok", "hebrew_installed": true, ...}   also wakes the server
  POST /upload/  -> one JSON answer at the end
  POST /scan     -> NDJSON stream: {"type":"progress",...} lines, then {"type":"done",...}
"""
from __future__ import annotations

import ctypes
import gc
import json
import queue
import threading
import time
import traceback

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

import pipeline
import reading

VERSION = "2.2.0"
MAX_BYTES = 20 * 1024 * 1024

app = FastAPI(title="ניהול תחקירים — OCR", version=VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# One scan at a time: the free plan has 512 MB, and two photos in flight would not fit.
_scan_lock = threading.Lock()


@app.on_event("startup")
def _warm():
    # load the line reader now, so the first scan after a wake-up does not pay for it
    threading.Thread(target=reading.line_reader, daemon=True).start()


@app.get("/")
def root():
    return {"status": "ok", "service": "ocr", "version": VERSION}


@app.get("/health")
def health():
    s = reading.status()
    return {"status": "ok", "version": VERSION, **s}


def _error(message: str, code: int = 400):
    return JSONResponse({"status": "error", "message": message}, status_code=code)


async def _read(file: UploadFile) -> bytes | None:
    data = await file.read()
    if not data or len(data) > MAX_BYTES:
        return None
    return data


def _release_memory():
    """Hand freed image buffers back to the system: the free plan has 512 MB and we stay well under."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _run(data: bytes, progress) -> dict:
    with _scan_lock:
        try:
            return pipeline.scan(data, progress)
        except Exception as exc:          # a bad photo must not take the server down
            if type(exc).__name__ == "UnidentifiedImageError":
                return {"status": "error", "message": "הקובץ שנבחר אינו תמונה שהשרת מכיר. נסו צילום JPG או PNG."}
            traceback.print_exc()
            return {"status": "error", "message": f"הפענוח נכשל: {type(exc).__name__}"}
        finally:
            _release_memory()


@app.post("/upload/")
async def upload(file: UploadFile = File(...), regions: str | None = Form(None)):
    data = await _read(file)
    if data is None:
        return _error("התמונה ריקה או גדולה מדי (עד 20MB).")
    # FastAPI runs a sync function in its thread pool, so the event loop stays free
    from starlette.concurrency import run_in_threadpool
    result = await run_in_threadpool(_run, data, lambda *_: None)
    return JSONResponse(result)


@app.post("/scan")
async def scan(file: UploadFile = File(...), regions: str | None = Form(None)):
    data = await _read(file)
    if data is None:
        return _error("התמונה ריקה או גדולה מדי (עד 20MB).")

    events: queue.Queue = queue.Queue()

    def progress(percent, stage):
        events.put({"type": "progress", "percent": int(percent), "stage": stage})

    def worker():
        if _scan_lock.locked():
            progress(2, "ממתין לסריקה אחרת שתסתיים")
        result = _run(data, progress)
        if result.get("status") == "success":
            events.put({"type": "done", **result})
        else:
            events.put({"type": "error", "message": result.get("message", "הפענוח נכשל")})
        events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        yield json.dumps({"type": "progress", "percent": 3, "stage": "התמונה התקבלה בשרת"}, ensure_ascii=False) + "\n"
        last = time.time()
        while True:
            try:
                item = events.get(timeout=10)
            except queue.Empty:
                # keep proxies from closing a quiet connection on a slow CPU
                yield "\n"
                continue
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"
            last = time.time()

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
