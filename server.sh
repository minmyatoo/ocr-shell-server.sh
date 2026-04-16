#!/usr/bin/env bash
# =============================================================================
# ocr-server.sh — Gemma OCR API Setup & Server for Google Cloud Shell
#
# Usage (from anywhere):
#   bash <(curl -fsSL https://raw.githubusercontent.com/YOUR_USER/YOUR_REPO/main/ocr-server.sh) \
#        --tunnel-key=YOUR_NGROK_TOKEN
#
# Arguments:
#   --tunnel-key=TOKEN   ngrok authtoken (required)
#   --model=MODEL        default model: gemma3 | qwen2.5vl  (default: qwen2.5vl)
#   --port=PORT          API port (default: 8000)
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
NGROK_TOKEN=""
DEFAULT_MODEL="qwen2.5vl:7b"
PORT=8000

for arg in "$@"; do
  case "$arg" in
    --tunnel-key=*) NGROK_TOKEN="${arg#*=}" ;;
    --model=gemma3) DEFAULT_MODEL="gemma3:4b" ;;
    --model=qwen2.5vl) DEFAULT_MODEL="qwen2.5vl:7b" ;;
    --port=*)       PORT="${arg#*=}" ;;
  esac
done

if [[ -z "$NGROK_TOKEN" ]]; then
  echo "ERROR: --tunnel-key is required."
  echo "Usage: bash ocr-server.sh --tunnel-key=YOUR_NGROK_TOKEN"
  exit 1
fi

echo "============================================"
echo " Gemma OCR API — Google Cloud Shell Setup"
echo " Model   : $DEFAULT_MODEL"
echo " Port    : $PORT"
echo "============================================"

# ---------------------------------------------------------------------------
# 1. System dependencies
# ---------------------------------------------------------------------------
echo "[1/6] Installing system dependencies..."
sudo apt-get update -q
sudo apt-get install -y -q zstd tesseract-ocr poppler-utils curl

# ---------------------------------------------------------------------------
# 2. Ollama
# ---------------------------------------------------------------------------
echo "[2/6] Installing Ollama..."
if ! command -v ollama &>/dev/null; then
  curl -fsSL https://ollama.ai/install.sh | sh
else
  echo "  Ollama already installed, skipping."
fi

# ---------------------------------------------------------------------------
# 3. Python packages
# ---------------------------------------------------------------------------
echo "[3/6] Installing Python packages..."
pip install -q fastapi "uvicorn[standard]" pyngrok pillow pytesseract \
               httpx nest-asyncio pdf2image requests

# ---------------------------------------------------------------------------
# 4. ngrok
# ---------------------------------------------------------------------------
echo "[4/6] Configuring ngrok..."
if ! command -v ngrok &>/dev/null; then
  curl -fsSL https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz \
    | sudo tar -xz -C /usr/local/bin
fi
ngrok config add-authtoken "$NGROK_TOKEN"

# ---------------------------------------------------------------------------
# 5. Write the Python server to a temp file
# ---------------------------------------------------------------------------
echo "[5/6] Writing server script..."
SERVER_PY="$(mktemp /tmp/ocr_server_XXXX.py)"
cat > "$SERVER_PY" << 'PYEOF'
import asyncio, base64, io, json, os, re, subprocess, time, threading
from typing import Optional

import httpx, nest_asyncio, pytesseract, uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pdf2image import convert_from_bytes
from PIL import Image
from pyngrok import conf, ngrok

# ---- Config (injected by shell) ----
import os
NGROK_TOKEN    = os.environ["NGROK_TOKEN"]
DEFAULT_MODEL  = os.environ.get("DEFAULT_MODEL", "qwen2.5vl:7b")
PORT           = int(os.environ.get("SERVER_PORT", "8000"))
OLLAMA_URL     = "http://localhost:11434/api/generate"
SUPPORTED_MODELS = {"gemma3": "gemma3:4b", "qwen2.5vl": "qwen2.5vl:7b"}
ALLOWED_MIME = {
    "image/png","image/jpeg","image/jpg","image/webp",
    "image/gif","image/tiff","image/bmp","application/pdf",
}
MAX_IMAGE_DIM = 1536
PDF_DPI       = 150
TESS_CONFIG   = "--oem 1 --psm 3"

# ---- Start Ollama ----
proc = subprocess.Popen(["ollama","serve"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
time.sleep(3)
print("Ollama started, PID:", proc.pid)

# ---- Pull models in parallel ----
print("Pulling models in parallel...")
pull_procs = [
    subprocess.Popen(["ollama","pull","gemma3:4b"]),
    subprocess.Popen(["ollama","pull","qwen2.5vl:7b"]),
]
for p in pull_procs: p.wait()
print("Models ready.")

import requests as _req
_resp = _req.get("http://localhost:11434/api/tags")
print("Available models:", [m["name"] for m in _resp.json()["models"]])

# ---- HTTP client ----
_http_client: Optional[httpx.AsyncClient] = None
def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(180.0),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
    return _http_client

# ---- Prompts ----
OCR_PROMPT = (
    "Extract ALL text from this image exactly as it appears. "
    "Preserve line breaks and formatting. Output only the extracted text, nothing else."
)
EXTRACT_PROMPT = """\
You are a document data extraction assistant.
Extract ALL text visible in the document and convert it into a structured JSON object.
Read every word, number, date, label, and value present in the document.
Group related fields together logically based on what you read.
Infer field names from the document's labels and headings.
Rules:
- Output ONLY the JSON object. No explanation, no markdown fences, no extra text.
- Use null for fields that are visible but illegible.
- Omit fields that are not present in the document.
- Numbers must be numeric (not strings). Dates must be strings in YYYY-MM-DD format.
- If multiple pages are provided, merge all data into a single JSON object."""

# ---- Image helpers ----
def img_to_b64(b): return base64.b64encode(b).decode()

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_IMAGE_DIM:
        scale = MAX_IMAGE_DIM / max(w, h)
        img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()

def pdf_to_images(pdf_bytes):
    pages = convert_from_bytes(pdf_bytes, dpi=PDF_DPI, fmt="jpeg")
    results = []
    for page in pages:
        buf = io.BytesIO()
        page.save(buf, format="JPEG", quality=85, optimize=True)
        results.append(buf.getvalue())
    return results

def file_to_image_list(raw, mime=None):
    is_pdf = (mime == "application/pdf") or raw[:4] == b"%PDF"
    if is_pdf:
        pages = pdf_to_images(raw)
        if not pages: raise ValueError("PDF produced no renderable pages")
        return [preprocess_image(p) for p in pages]
    return [preprocess_image(raw)]

# ---- Core async functions ----
async def run_ocr(image_bytes, model=DEFAULT_MODEL):
    payload = {"model":model,"prompt":OCR_PROMPT,"images":[img_to_b64(image_bytes)],"stream":False}
    r = await get_http_client().post(OLLAMA_URL, json=payload)
    r.raise_for_status()
    return r.json()["response"].strip()

async def run_extract(image_bytes_list, model=DEFAULT_MODEL):
    payload = {"model":model,"prompt":EXTRACT_PROMPT,"images":[img_to_b64(b) for b in image_bytes_list],"stream":False}
    r = await get_http_client().post(OLLAMA_URL, json=payload)
    r.raise_for_status()
    raw_text = r.json()["response"].strip()
    raw_text = re.sub(r"^```(?:json)?\s*","",raw_text,flags=re.IGNORECASE)
    raw_text = re.sub(r"\s*```$","",raw_text)
    try: return json.loads(raw_text)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", raw_text)
        if m: return json.loads(m.group())
        raise ValueError(f"Model did not return valid JSON.\nRaw response:\n{raw_text}")

async def ocr_bytes(raw, model=DEFAULT_MODEL, mime=None):
    pages = file_to_image_list(raw, mime)
    if len(pages) == 1: return await run_ocr(pages[0], model=model)
    tasks = [run_ocr(p, model=model) for p in pages]
    results = await asyncio.gather(*tasks)
    return "\n\n".join(f"--- Page {i} ---\n{t}" for i, t in enumerate(results,1))

async def warm_model(model):
    try:
        await get_http_client().post(OLLAMA_URL, json={"model":model,"prompt":"Hi","stream":False}, timeout=60)
        print(f"Model warmed: {model}")
    except Exception as e:
        print(f"Warm-up skipped for {model}: {e}")

# ---- FastAPI app ----
app = FastAPI(title="Gemma OCR", version="2.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])

@app.on_event("startup")
async def startup_event():
    await asyncio.gather(warm_model("gemma3:4b"), warm_model("qwen2.5vl:7b"))

@app.get("/")
def root():
    return {"status":"ok","models":SUPPORTED_MODELS,"default_model":DEFAULT_MODEL,
            "endpoints":["/ocr","/ocr/extract","/ocr/tesseract","/ocr/url","/ocr/extract/url"]}

@app.post("/ocr")
async def ocr_upload(file: UploadFile=File(...), model: str=Query(default=DEFAULT_MODEL)):
    if file.content_type not in ALLOWED_MIME:
        raise HTTPException(400,f"Unsupported file type '{file.content_type}'")
    raw = await file.read()
    try: text = await ocr_bytes(raw, model=model, mime=file.content_type)
    except Exception as exc: raise HTTPException(500,f"OCR failed: {exc}")
    return {"filename":file.filename,"text":text,"model":model,"engine":"ollama"}

@app.post("/ocr/extract")
async def ocr_extract_upload(file: UploadFile=File(...), model: str=Query(default=DEFAULT_MODEL)):
    if file.content_type not in ALLOWED_MIME:
        raise HTTPException(400,f"Unsupported file type '{file.content_type}'")
    raw = await file.read()
    try:
        pages = file_to_image_list(raw, mime=file.content_type)
        data  = await run_extract(pages, model=model)
    except ValueError as exc: raise HTTPException(422,str(exc))
    except Exception as exc: raise HTTPException(500,f"Extraction failed: {exc}")
    return {"filename":file.filename,"data":data,"model":model,"engine":"ollama"}

@app.post("/ocr/extract/url")
async def ocr_extract_url(body: dict):
    url = body.get("url")
    if not url: raise HTTPException(400,'Provide {"url": "..."}')
    model = body.get("model", DEFAULT_MODEL)
    try:
        resp = await get_http_client().get(url, timeout=30); resp.raise_for_status()
        raw  = resp.content; mime = resp.headers.get("content-type","").split(";")[0].strip()
    except Exception as exc: raise HTTPException(400,f"Could not fetch URL: {exc}")
    try:
        pages = file_to_image_list(raw, mime=mime)
        data  = await run_extract(pages, model=model)
    except ValueError as exc: raise HTTPException(422,str(exc))
    except Exception as exc: raise HTTPException(500,f"Extraction failed: {exc}")
    return {"url":url,"data":data,"model":model,"engine":"ollama"}

@app.post("/ocr/url")
async def ocr_url(body: dict):
    url = body.get("url")
    if not url: raise HTTPException(400,'Provide {"url": "..."}')
    model = body.get("model", DEFAULT_MODEL)
    try:
        resp = await get_http_client().get(url, timeout=30); resp.raise_for_status()
        raw  = resp.content; mime = resp.headers.get("content-type","").split(";")[0].strip()
    except Exception as exc: raise HTTPException(400,f"Could not fetch URL: {exc}")
    try: text = await ocr_bytes(raw, model=model, mime=mime)
    except Exception as exc: raise HTTPException(500,f"OCR failed: {exc}")
    return {"url":url,"text":text,"model":model,"engine":"ollama"}

@app.post("/ocr/tesseract")
async def ocr_tesseract(file: UploadFile=File(...)):
    raw  = await file.read()
    mime = file.content_type or ""
    try:
        pages = file_to_image_list(raw, mime=mime)
        if len(pages)==1:
            text = pytesseract.image_to_string(Image.open(io.BytesIO(pages[0])), config=TESS_CONFIG)
        else:
            parts = [f"--- Page {i} ---\n{pytesseract.image_to_string(Image.open(io.BytesIO(p)),config=TESS_CONFIG)}"
                     for i,p in enumerate(pages,1)]
            text = "\n\n".join(parts)
    except Exception as exc: raise HTTPException(500,f"Tesseract OCR failed: {exc}")
    return {"filename":file.filename,"text":text,"engine":"tesseract"}

# ---- ngrok + uvicorn ----
nest_asyncio.apply()
conf.get_default().auth_token = NGROK_TOKEN
tunnel = ngrok.connect(PORT, bind_tls=True)
PUBLIC_URL = tunnel.public_url

print(f"\nOCR API live at: {PUBLIC_URL}")
print(f"  POST {PUBLIC_URL}/ocr")
print(f"  POST {PUBLIC_URL}/ocr/extract")
print(f"  POST {PUBLIC_URL}/ocr/extract/url")
print(f"  POST {PUBLIC_URL}/ocr/url")
print(f"  POST {PUBLIC_URL}/ocr/tesseract")
print(f"  GET  {PUBLIC_URL}/docs\n")

t = threading.Thread(
    target=uvicorn.run, args=(app,),
    kwargs={"host":"0.0.0.0","port":PORT,"log_level":"warning"},
    daemon=True,
)
t.start()
print("Server running. Use the ngrok URL above to call the API.")

# Keep alive
while True: time.sleep(60)
PYEOF

# ---------------------------------------------------------------------------
# 6. Run the server
# ---------------------------------------------------------------------------
echo "[6/6] Launching OCR server..."
export NGROK_TOKEN="$NGROK_TOKEN"
export DEFAULT_MODEL="$DEFAULT_MODEL"
export SERVER_PORT="$PORT"

python3 "$SERVER_PY"
