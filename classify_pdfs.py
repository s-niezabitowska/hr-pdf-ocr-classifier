import os
import re
import fitz  # PyMuPDF
import pytesseract
import pandas as pd
import numpy as np
import cv2
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# -----------------------------
# Configuration (Relative URLs removed for Portability)
# -----------------------------
# Default paths assume local project subdirectories or standard environment variables
pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if "TESSDATA_PREFIX" not in os.environ:
    os.environ["TESSDATA_PREFIX"] = os.getenv("TESSDATA_PREFIX_DIR", r"C:\Program Files\Tesseract-OCR\tessdata")

PDF_FOLDER = os.getenv("PDF_INPUT_FOLDER", r"./data/input_pdfs")
OUTPUT_FILE = os.getenv("XLSX_OUTPUT_FILE", r"./data/output/classification_results.xlsx")

# Speed knobs
DIGITAL_PAGES_TO_READ = 2          # read first N pages for digital PDFs
OCR_TRIAGE_PAGES = 1               # OCR only page 1 for triage
OCR_TRIAGE_DPI = 160               # low DPI for speed
OCR_DEEP_PAGES = 2                 # if relevant, OCR up to this many pages
OCR_DEEP_DPI = 220                 # moderate DPI for better extraction
MIN_TEXT_CHARS = 80                # if OCR produces less than this, treat as weak

PARALLEL = True
MAX_WORKERS = max(1, (os.cpu_count() or 4) - 1)

DEBUG = False  # set True if you want OCR length prints


# -----------------------------
# Normalisation helpers
# -----------------------------
def normalise_for_match(text: str) -> str:
    """Normalise for keyword matching (not for numeric extraction)."""
    t = text.lower()
    t = t.replace("0", "o").replace("1", "l").replace("5", "s")
    t = re.sub(r"\s+", " ", t)
    return t


def normalise_digits(token: str) -> str:
    """Convert common OCR digit confusions and keep digits only."""
    if not token:
        return ""
    token = token.replace("O", "0").replace("o", "0")
    token = token.replace("I", "1").replace("l", "1")
    token = token.replace("S", "5").replace("s", "5")
    return re.sub(r"\D", "", token)


# -----------------------------
# Classification
# -----------------------------
def classify_document(text: str):
    t = normalise_for_match(text)

    if "contract of employment" in t or "terms and conditions of employment" in t:
        return "Employment Contract", "High"

    if "this contract of employment is made between" in t:
        return "Employment Contract", "Very High"

    if ("offer" in t and "employment" in t) or ("we are pleased to offer" in t) or ("employment offer" in t):
        return "Offer Letter", "High"

    if ("statement of main terms and conditions" in t) or ("principal statement" in t):
        return "Likely Employment Document", "Medium"

    return "Other", "Low"


# -----------------------------
# Field Extraction
# -----------------------------
def extract_fields(text: str) -> dict:
    """
    Extract:
      - Employee ID (digits only)
      - Employee Name
      - Job Title
      - Start Date
      - Salary (normalised numeric string)
    Fields are optional; return blank when not found.
    """

    data = {
        "Employee ID": "",
        "Employee Name": "",
        "Job Title": "",
        "Start Date": "",
        "Salary": ""
    }

    if not text or len(text.strip()) < 20:
        return data

    raw = text
    compact = re.sub(r"\s+", " ", raw.replace("\n", " ")).strip()
    tmatch = normalise_for_match(raw)

    # -----------------------------
    # Employee ID (digits only)
    # Prefer labelled fields; fallback to 5–8 digit sequences
    # -----------------------------
    labelled_patterns = [
        r"(?:employee\s*id|emp\s*id|employee\s*no|emp\s*no|staff\s*id|personnel\s*number|employee\s*number)\s*[:\-]?\s*([A-Za-z0-9]{3,})",
        r"(?:employee\s*no/sgid)\s*[:\-]?\s*([A-Za-z0-9]{3,})",
        r"(?:branch/dept)\s*[:\-]?\s*([A-Za-z0-9]{3,})",
        r"(?:dept)\s*[:\-]?\s*([A-Za-z0-9]{3,})"
    ]

    candidates = []
    for pat in labelled_patterns:
        m = re.search(pat, compact, re.IGNORECASE)
        if m:
            digits = normalise_digits(m.group(1))
            if 5 <= len(digits) <= 8:
                candidates.append(digits)

    candidates.extend(re.findall(r"\b[0-9]{5,8}\b", compact))

    # pick first unique candidate
    seen = set()
    filtered = []
    for c in candidates:
        if c and c.isdigit() and c not in seen:
            seen.add(c)
            filtered.append(c)

    data["Employee ID"] = filtered[0] if filtered else ""

    # -----------------------------
    # Employee Name
    # -----------------------------
    name = ""

    m = re.search(r"dear\s+(?:mr|mrs|ms)?\s*([a-z]+(?:\s+[a-z]+)+)\s*,", tmatch, re.IGNORECASE)
    if m:
        name = m.group(1).strip()

    if not name:
        m2 = re.search(r"(?:employee name)\s*[:\-]?\s*([a-z]+(?:\s+[a-z]+)+)", tmatch, re.IGNORECASE)
        if m2:
            name = m2.group(1).strip()

    if not name:
        candidates = re.findall(r"\b[a-z]+(?:\s+[a-z]+){1,2}\b", tmatch)
        for c in candidates:
            words = c.split()
            if len(words) >= 2 and all(w.isalpha() for w in words):
                if words[0] not in {"and", "terms", "conditions", "employee"}:
                    name = c
                    break

    if name:
        name = name.replace("mr ", "").replace("mrs ", "").replace("ms ", "")
        name = name.strip()

    data["Employee Name"] = name

    # -----------------------------
    # Job Title
    # -----------------------------
    job = ""
    job_patterns = [
        r"offer you the position of\s+(.+?)(?:\s+for\s+|\s+based\s+at\s+|\s+based\s+on\s+|\s+reporting\s+to\s+|[.])",
        r"your job title is\s+(.+?)(?:\s+in addition|\s+and you|\s+\.|[.])",
        r"(?:job title)\s*[:\-]?\s+(.+?)(?:\s+grade|\s+line manager|\s+place of work|\s+start date|[.])",
        r"(?:position)\s*[:\-]?\s+(.+?)(?:\s+in addition|\s+\.|[.])"
    ]

    for pat in job_patterns:
        m = re.search(pat, tmatch, re.IGNORECASE)
        if m:
            job = m.group(1).strip()
            break

    if job:
        job = re.sub(r"\s{2,}", " ", job)
        job = job.strip(" -:\t")

    data["Job Title"] = job

    # -----------------------------
    # Start Date
    # -----------------------------
    start_date = ""
    date_patterns = [
        r"(?:start date)\s*[:\-]?\s*([0-9]{1,2}\s+[a-z]+\s+[0-9]{4})",
        r"(?:commencement date)\s*[:\-]?\s*([0-9]{1,2}\s+[a-z]+\s+[0-9]{4})",
        r"(?:date of commencement is(?: the)?)\s+([0-9]{1,2})(?:st|nd|rd|th)?\s+of\s+([a-z]+)\s+([0-9]{4})",
        r"(?:effective date of commencement of your employment is[:\s]+)\s*([0-9]{1,2}\s+[a-z]+\s+[0-9]{4})",
        r"(?:your date of commencement is(?: the)?)\s+([0-9]{1,2})(?:st|nd|rd|th)?\s+of\s+([a-z]+)\s+([0-9]{4})",
        r"(?:your date of commencement is)\s+the\s+([0-9]{1,2})(?:st|nd|rd|th)?\s+of\s+([a-z]+)\s+([0-9]{4})"
    ]

    for pat in date_patterns:
        m = re.search(pat, tmatch, re.IGNORECASE)
        if m:
            if len(m.groups()) == 3 and m.group(2).isalpha():
                start_date = f"{m.group(1)} {m.group(2)} {m.group(3)}"
            else:
                start_date = m.group(1)
            break

    data["Start Date"] = start_date

    # -----------------------------
    # Salary
    # -----------------------------
    salary = ""
    salary_patterns = [
        r"(?:your salary will be|your salary is)\s*£\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?)",
        r"(?:basic salary|annual salary|salary)\s*[:\-]?\s*£\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?)"
    ]
    for pat in salary_patterns:
        m = re.search(pat, compact, re.IGNORECASE)
        if m:
            salary = m.group(1).replace(",", "")
            break

    data["Salary"] = salary

    return data


# -----------------------------
# Digital extraction (first N pages only)
# -----------------------------
def extract_text_digital_first_pages(pdf_path: str, pages_to_read: int) -> str:
    try:
        doc = fitz.open(pdf_path)
        n = min(pages_to_read, doc.page_count)
        parts = []
        for i in range(n):
            parts.append(doc.load_page(i).get_text())
        doc.close()
        txt = "".join(parts).strip()
        return txt if len(txt) >= 50 else ""
    except:
        return ""


# -----------------------------
# OCR via PyMuPDF rendering
# -----------------------------
def preprocess_image_fast(pil_or_np_img):
    img = np.array(pil_or_np_img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    gray = cv2.convertScaleAbs(gray, alpha=1.3, beta=0)
    _, bw = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)
    return bw


def ocr_page(doc: fitz.Document, page_index: int, dpi: int) -> str:
    zoom = dpi / 72.0
    page = doc.load_page(page_index)
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n >= 3:
        img = img[:, :, :3]  # RGB
    processed = preprocess_image_fast(img)

    return pytesseract.image_to_string(processed, lang="eng", config="--oem 3 --psm 6")


def extract_text_ocr_fast(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)

        triage_text = ""
        if doc.page_count > 0:
            triage_text = ocr_page(doc, 0, OCR_TRIAGE_DPI).strip()

        if len(triage_text) < MIN_TEXT_CHARS:
            doc.close()
            return triage_text

        doc_type, _ = classify_document(triage_text)

        if doc_type in ("Employment Contract", "Offer Letter", "Likely Employment Document"):
            deep_pages = min(OCR_DEEP_PAGES, doc.page_count)
            parts = [triage_text]
            for i in range(1, deep_pages):
                parts.append(ocr_page(doc, i, OCR_DEEP_DPI))
            doc.close()
            return "\n".join(parts).strip()

        doc.close()
        return triage_text

    except Exception:
        return ""


# -----------------------------
# Process one file
# -----------------------------
def process_one(file_name: str) -> dict:
    file_path = os.path.join(PDF_FOLDER, file_name)

    text = extract_text_digital_first_pages(file_path, DIGITAL_PAGES_TO_READ)
    method = "Digital"

    if not text:
        method = "OCR"
        text = extract_text_ocr_fast(file_path)
        if DEBUG:
            print(f"OCR text length for {file_name}: {len(text)}")

    if len(text.strip()) < 50:
        doc_type, confidence = "Unreadable / Empty", "N/A"
    else:
        doc_type, confidence = classify_document(text)

    extracted = extract_fields(text)

    return {
        "File Name": file_name,
        "Method": method,
        "Document Type": doc_type,
        "Confidence": confidence,
        "Text Length": len(text),

        "Employee ID": extracted["Employee ID"],
        "Employee Name": extracted["Employee Name"],
        "Job Title": extracted["Job Title"],
        "Start Date": extracted["Start Date"],
        "Salary": extracted["Salary"]
    }


# -----------------------------
# Main
# -----------------------------
def process_pdfs():
    if not os.path.exists(PDF_FOLDER):
        print(f"Input folder not found: {PDF_FOLDER}. Creating directory structure template...")
        os.makedirs(PDF_FOLDER, exist_ok=True)
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        return pd.DataFrame()

    files = sorted([f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")])

    results = []
    if not PARALLEL or len(files) < 8:
        for f in tqdm(files, desc="Processing PDFs"):
            results.append(process_one(f))
    else:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(process_one, f) for f in files]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Processing PDFs"):
                results.append(fut.result())
        results.sort(key=lambda r: r["File Name"].lower())

    return pd.DataFrame(results)


def save_results(df: pd.DataFrame):
    if df.empty:
        print("No data processed. Skipping file save.")
        return
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_excel(OUTPUT_FILE, index=False)
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    df = process_pdfs()
    save_results(df)