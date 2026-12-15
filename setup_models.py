"""Build step: put HeOCR's Hebrew Tesseract model in /app/tessdata and drop the package's unused models."""
import os
import shutil

import heocr

d = os.path.join(os.path.dirname(heocr.__file__), "models_data")
target = os.environ.get("TESSDATA_DIR", "/app/tessdata")
os.makedirs(target, exist_ok=True)
shutil.copy(os.path.join(d, "heocr_modern_measured.traineddata"), target)
for name in ("heocr_lines_handwriting.onnx", "heocr_lines_print.onnx", "uvdoc_flat_int8.onnx",
             "heocr_phist_measured.traineddata", "heocr_literature.traineddata", "heocr_pointed.traineddata"):
    p = os.path.join(d, name)
    if os.path.exists(p):
        os.remove(p)
print("models ready:", sorted(os.listdir(target)))
