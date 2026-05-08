"""
MedSaathi - FastAPI Backend
AI Health Translator for Bharat

Endpoints:
  POST /api/v1/reports/upload      - Upload medical report (PDF/Image/DOCX/Audio)
  GET  /api/v1/reports/{id}        - Get processed report
  GET  /api/v1/reports/{id}/status - Check processing status
  GET  /api/v1/config/languages    - Supported languages
  GET  /api/v1/health              - Health check
  POST /api/v1/translate-pure      - Translate to pure local language
  GET  /api/v1/whatsapp/webhook    - WhatsApp webhook health check
  POST /api/v1/whatsapp/webhook    - Twilio WhatsApp incoming messages
"""

import os
import sys
import uuid
import logging
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# Load env before other imports so llm.py picks up credentials
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

import file_Utilis as file_utils
import llm as llm_module
import agents as agents_module
import whatsapp as whatsapp_module

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("medsaathi")

# ---------------------------------------------------------------------------
# App init
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MedSaathi API",
    description="AI Health Translator for Bharat — upload medical reports, get plain-language explanations",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated audio files
AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "static", "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "..", "static")), name="static")

# ---------------------------------------------------------------------------
# In-memory store (swap to SQLite/Postgres later)
# ---------------------------------------------------------------------------
reports_store: dict = {}

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class ReportStatus(BaseModel):
    report_id: str
    status: str  # pending | processing | completed | failed
    message: str = ""

class TestResult(BaseModel):
    name: str
    value: Optional[str] = None
    unit: Optional[str] = None
    reference_range: Optional[str] = None
    severity: Optional[str] = None  # NORMAL | BORDERLINE | SEEK_CARE

class ReportResponse(BaseModel):
    report_id: str
    status: str
    file_type: str = ""
    language: str = "en"
    extracted_text: str = ""
    explanation: str = ""
    doctor_note: str = "Please consult your doctor for further guidance."
    created_at: str = ""

class LanguageOption(BaseModel):
    code: str
    name: str

# ---------------------------------------------------------------------------
# Supported languages
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES = [
    {"code": "en", "name": "English"},
    {"code": "te", "name": "Telugu"},
    {"code": "hi", "name": "Hindi"},
    {"code": "bn", "name": "Bengali"},
]


# ---------------------------------------------------------------------------
# MedSaathi system prompt for GPT-4o
# ---------------------------------------------------------------------------
MEDSAATHI_SYSTEM_PROMPT = """You are MedSaathi, a health literacy assistant for Indian patients.

Your job is to explain medical report results in simple, plain language that a person with NO medical background can understand.

RULES — follow strictly:
1. Use Grade 6 reading level. Short sentences. Simple words.
2. NEVER diagnose or prescribe medication.
3. NEVER generate severity labels — those are provided separately.
4. For each test value, explain:
   - What the test measures (in simple terms, use analogies)
   - Whether the value appears normal, low, or high compared to the reference range
   - What it might mean in everyday terms
5. Always end with: "Please consult your doctor for further guidance."
6. Be warm, reassuring, and respectful.
7. If the report is unclear or you cannot extract values, say so honestly.
"""


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------

@app.get("/api/v1/health")
def health_check():
    return {"status": "ok", "service": "MedSaathi API", "version": "0.1.0"}


@app.get("/api/v1/config/languages")
def get_languages():
    return {"languages": SUPPORTED_LANGUAGES}


@app.post("/api/v1/reports/upload")
async def upload_report(
    file: UploadFile = File(...),
    language: str = Form(default="en"),
):
    """
    Upload a medical report file (PDF, image, DOCX, or audio).
    Returns report_id and immediately begins processing.
    """
    report_id = uuid.uuid4().hex

    # Validate language
    valid_codes = [lang["code"] for lang in SUPPORTED_LANGUAGES]
    if language not in valid_codes:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {language}. Supported: {valid_codes}")

    # Validate file type
    try:
        file_utils.detect_file_type(file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Save the uploaded file
    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    saved_path = file_utils.save_upload(file_bytes, file.filename)

    # Store initial status
    reports_store[report_id] = {
        "report_id": report_id,
        "status": "processing",
        "file_path": saved_path,
        "original_filename": file.filename,
        "language": language,
        "created_at": datetime.now().isoformat(),
        "extracted_text": "",
        "explanation": "",
        "file_type": "",
    }

    # Process synchronously for now (move to Celery later for async)
    try:
        # Step 1: Extract text from file
        logger.info(f"[Pipeline] Step 1: Extracting text from {file.filename}...")
        extraction = file_utils.extract_text(saved_path, file.filename)
        reports_store[report_id]["extracted_text"] = extraction["extracted_text"]
        reports_store[report_id]["file_type"] = extraction["file_type"]

        # Step 1b: Prepare image base64 for imaging files (ECG, X-Ray, MRI, etc.)
        image_b64 = None
        if extraction["file_type"] == "image":
            logger.info(f"[Pipeline] Step 1b: Preparing image base64 for Vision LLM...")
            import base64, mimetypes
            mime_type = mimetypes.guess_type(file.filename)[0] or "image/png"
            image_b64 = f"data:{mime_type};base64,{base64.b64encode(file_bytes).decode('utf-8')}"

        # Step 2: Run agentic AI pipeline (NER + severity + imaging + explanation)
        logger.info(f"[Pipeline] Step 2: Running agentic AI pipeline (language={language})...")
        pipeline_result = agents_module.run_agent_pipeline(
            extracted_text=extraction["extracted_text"],
            language=language,
            image_b64=image_b64,
            original_filename=file.filename,
        )

        reports_store[report_id]["explanation"] = pipeline_result["explanation"]
        reports_store[report_id]["doctor_note"] = pipeline_result["doctor_note"]
        reports_store[report_id]["report_type_detail"] = pipeline_result["report_type"]
        reports_store[report_id]["entities"] = pipeline_result["entities"]
        reports_store[report_id]["severity_data"] = pipeline_result["severity_data"]
        reports_store[report_id]["department_recommendation"] = pipeline_result.get("department_recommendation", {})
        reports_store[report_id]["imaging_analysis"] = pipeline_result.get("imaging_analysis")
        reports_store[report_id]["status"] = "completed"
        logger.info(f"[Pipeline] Pipeline complete for report {report_id}")

    except Exception as e:
        logger.error(f"Processing failed for report {report_id}: {e}", exc_info=True)
        reports_store[report_id]["status"] = "failed"
        reports_store[report_id]["explanation"] = f"Processing error: {str(e)}"

    return {
        "report_id": report_id,
        "status": reports_store[report_id]["status"],
        "message": "Report uploaded and processed." if reports_store[report_id]["status"] == "completed" else "Processing failed.",
    }


@app.get("/api/v1/reports/{report_id}")
def get_report(report_id: str):
    """Get the full processed report by ID."""
    if report_id not in reports_store:
        raise HTTPException(status_code=404, detail="Report not found")

    r = reports_store[report_id]
    return {
        "report_id": r["report_id"],
        "status": r["status"],
        "file_type": r.get("file_type", ""),
        "language": r.get("language", "en"),
        "extracted_text": r.get("extracted_text", ""),
        "explanation": r.get("explanation", ""),
        "doctor_note": r.get("doctor_note", "Please consult your doctor for further guidance."),
        "report_type_detail": r.get("report_type_detail", {}),
        "entities": r.get("entities", []),
        "severity_data": r.get("severity_data", []),
        "department_recommendation": r.get("department_recommendation", {}),
        "imaging_analysis": r.get("imaging_analysis"),
        "created_at": r.get("created_at", ""),
    }


@app.get("/api/v1/reports/{report_id}/status")
def get_report_status(report_id: str):
    """Check processing status of a report."""
    if report_id not in reports_store:
        raise HTTPException(status_code=404, detail="Report not found")

    r = reports_store[report_id]
    return {
        "report_id": r["report_id"],
        "status": r["status"],
    }


# ---------------------------------------------------------------------------
# Pure Language Translation Endpoint
# ---------------------------------------------------------------------------
class TranslateRequest(BaseModel):
    explanation: str
    language: str


@app.post("/api/v1/translate-pure")
def translate_to_pure(request: TranslateRequest):
    """
    Translate a mixed-language explanation into pure local language.
    
    Request body:
        - explanation: The mixed-language explanation text
        - language: Target language code (te, hi, en)
    
    Returns:
        - pure_explanation: The translated text in pure local language
    """
    logger.info(f"[TranslatePure] Request received: language={request.language}, text_len={len(request.explanation)}")
    
    if request.language == "en":
        return {"pure_explanation": request.explanation}
    
    try:
        pure_text = agents_module.translate_to_pure_language(
            mixed_explanation=request.explanation,
            language=request.language
        )
        logger.info(f"[TranslatePure] Translation complete: output_len={len(pure_text)}")
        return {"pure_explanation": pure_text}
    except Exception as e:
        logger.error(f"[TranslatePure] Translation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")


# ---------------------------------------------------------------------------
# WhatsApp Webhook (Twilio)
# ---------------------------------------------------------------------------

@app.get("/api/v1/whatsapp/webhook")
def whatsapp_verify():
    """Health check for WhatsApp webhook URL."""
    return {"status": "ok", "webhook": "whatsapp"}


@app.post("/api/v1/whatsapp/webhook")
async def whatsapp_incoming(request: Request):
    """
    Twilio WhatsApp webhook — receives incoming messages.
    Twilio sends form-encoded POST with: From, Body, NumMedia, MediaUrl0, MediaContentType0, etc.
    """
    form_data = await request.form()
    form_dict = dict(form_data)
    logger.info(f"[WhatsApp Webhook] Incoming from {form_dict.get('From', 'unknown')}")

    twiml_response = await whatsapp_module.handle_incoming_message(form_dict)
    return PlainTextResponse(content=twiml_response, media_type="application/xml")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)