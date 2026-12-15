# OCR server for ניהול תחקירים — runs entirely on this machine, no outside OCR service.
FROM python:3.12-slim

# Tesseract (second opinions on uncertain cells) + the libraries OpenCV needs
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Models, all free and Apache-2.0:
#  - HeOCR's line reader (heocr_lines_modern.onnx) ships inside the heocr package itself.
#  - HeOCR's Hebrew Tesseract model also ships there; copy it next to Tesseract's English one.
#  - The other heavy models in the package are not used: remove them to keep the image small.
COPY setup_models.py .
RUN python setup_models.py
RUN cp /usr/share/tesseract-ocr/*/tessdata/eng.traineddata /app/tessdata/

COPY *.py ./
ENV TESSDATA_DIR=/app/tessdata \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PYTHONUNBUFFERED=1

# Render sets $PORT
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
