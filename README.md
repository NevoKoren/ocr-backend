# שרת הסריקה — ניהול תחקירים (גרסה 2.0)

Reads a phone photo of an Excel table on a computer screen and returns, for each person:
phone number, meeting date, meeting time, and the name when it can.

Everything runs on this server. No outside OCR service, no API key, nothing stored.

## How it works
1. **geometry.py** — finds the monitor in the photo and flattens it, evens out glare and
   moiré, then finds the table's rows and columns (from gridlines, text gaps and text alignment).
2. **reading.py** — reads each cell with HeOCR's line reader (a small Hebrew+digits model,
   Apache-2.0, runs on CPU). Unsure phone/date/time cells get a second reading from Tesseract.
3. **fields.py** — decides which column is the phone, date, time and name *by content*
   (e.g. the column where most cells are Israeli mobile numbers), so column order never matters.
   Rows that look wrong (a year unlike the others, a past date, a time outside 06–22,
   a second reader disagreeing) come back with `flags`, and the site marks them orange.

## Endpoints (same as the previous server)
- `GET /health` — status; also wakes the server
- `POST /upload/` — form field `file`; one JSON answer
- `POST /scan` — form field `file`; NDJSON stream of progress lines, then the result

Answer: `{"status": "success", "data": [{"name", "phone", "date", "time", "confidence", "flags"}], "debug": {...}}`

## Deploy on Render
Docker runtime, free instance, health check path `/health`. No environment variables needed.
