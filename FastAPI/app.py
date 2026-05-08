"""
MedSaathi - Streamlit Frontend
Calls FastAPI backend endpoints for medical report processing.

Run:  streamlit run app.py
Make sure FastAPI is running at http://localhost:8000 first.
"""

import streamlit as st
import requests
import logging
import time
import json
import io
import re
import os
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from streamlit.components.v1 import html as st_html
from gtts import gTTS

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("medsaathi.streamlit")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_BASE_URL = "http://localhost:8001"

SUPPORTED_EXTENSIONS = [
    "pdf", "jpg", "jpeg", "png", "bmp", "tiff", "webp",
    "docx", "mp3", "wav", "ogg", "m4a", "flac",
]

# gTTS language mapping
GTTS_LANG_MAP = {
    "en": "en",
    "te": "te",
    "hi": "hi",
    "bn": "bn",
}

# Language code to display name mapping
LANGUAGE_NAMES = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
    "bn": "Bengali",
}


def generate_tts_audio(text: str, language: str) -> bytes:
    """Generate TTS audio bytes (MP3) using gTTS."""
    if not text or not text.strip():
        logger.warning("TTS: Empty text provided, skipping audio generation")
        return b""
    
    # Clean text for TTS - remove problematic characters
    clean_text = text.replace("✅", "normal").replace("⚠️", "attention").replace("🔴", "urgent")
    clean_text = clean_text.replace("👨‍⚕️", "").replace("📋", "").replace("🔬", "").replace("📄", "")
    clean_text = clean_text.replace("🏥", "").replace("🔊", "").replace("🎧", "")
    clean_text = clean_text.replace("ℹ️", "").replace("❓", "").replace("⬇️", "")
    # Remove other emoji patterns - keep Telugu, Hindi, and Bengali scripts
    clean_text = re.sub(r'[^\w\s\.,!?;:\-\(\)\'\"।॥\u0C00-\u0C7F\u0900-\u097F\u0980-\u09FF]', ' ', clean_text)
    clean_text = ' '.join(clean_text.split())  # Normalize whitespace
    
    # Limit text length for TTS
    MAX_TTS_LENGTH = 5000
    if len(clean_text) > MAX_TTS_LENGTH:
        logger.warning(f"TTS: Text too long ({len(clean_text)} chars), truncating to {MAX_TTS_LENGTH}")
        clean_text = clean_text[:MAX_TTS_LENGTH]
    
    gtts_lang = GTTS_LANG_MAP.get(language, "en")
    logger.info(f"Generating TTS audio (gTTS): lang={gtts_lang}, text_len={len(clean_text)}")

    try:
        tts = gTTS(text=clean_text, lang=gtts_lang, slow=False)
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        audio_bytes = audio_buffer.read()
        
        if audio_bytes and len(audio_bytes) > 0:
            logger.info(f"TTS (gTTS) audio generated — {len(audio_bytes)} bytes")
            return audio_bytes
        else:
            logger.warning("gTTS: Generated audio is empty")
            return b""
    except Exception as e:
        logger.error(f"gTTS failed: {e}", exc_info=True)
        return b""


def build_full_report_text(report: dict) -> str:
    """Build a readable text version of the full report for TTS playback."""
    parts = []
    # Report type
    rt_detail = report.get("report_type_detail", {})
    rt = rt_detail.get("report_type", "medical").replace("_", " ")
    parts.append(f"Report type: {rt}.")

    # Severity summary
    severity_data = report.get("severity_data", [])
    if severity_data:
        normal = sum(1 for e in severity_data if e.get("severity") == "NORMAL")
        border = sum(1 for e in severity_data if e.get("severity") == "BORDERLINE")
        seek = sum(1 for e in severity_data if e.get("severity") == "SEEK_CARE")
        parts.append(f"Out of {len(severity_data)} tests: {normal} are normal, {border} are borderline, {seek} need attention.")

        # Individual test results
        for ent in severity_data:
            name = ent.get("test_name", "")
            val = ent.get("value", "")
            unit = ent.get("unit", "")
            sev = ent.get("severity", "NORMAL")
            sev_label = {"NORMAL": "normal", "BORDERLINE": "borderline", "SEEK_CARE": "needs attention"}.get(sev, sev)
            parts.append(f"{name}: {val} {unit}, status is {sev_label}.")

    # Explanation
    explanation = report.get("explanation", "")
    if explanation:
        parts.append("Here is the detailed explanation.")
        parts.append(explanation)

    # Doctor note
    doctor_note = report.get("doctor_note", "")
    if doctor_note:
        parts.append(doctor_note)

    return " ".join(parts)

# ---------------------------------------------------------------------------
# Helper: call FastAPI endpoints
# ---------------------------------------------------------------------------
def check_api_health() -> bool:
    """Check if FastAPI backend is running."""
    logger.info("Checking FastAPI health endpoint...")
    try:
        resp = requests.get(f"{API_BASE_URL}/api/v1/health", timeout=5)
        if resp.status_code == 200:
            logger.info(f"API health check passed: {resp.json()}")
            return True
        else:
            logger.warning(f"API health check failed with status: {resp.status_code}")
            return False
    except requests.ConnectionError:
        logger.error("Cannot connect to FastAPI backend. Is it running?")
        return False
    except Exception as e:
        logger.error(f"API health check error: {e}")
        return False


def fetch_languages() -> list:
    """Fetch supported languages from FastAPI."""
    logger.info("Fetching supported languages from API...")
    try:
        resp = requests.get(f"{API_BASE_URL}/api/v1/config/languages", timeout=5)
        resp.raise_for_status()
        languages = resp.json().get("languages", [])
        logger.info(f"Fetched {len(languages)} languages: {[l['code'] for l in languages]}")
        return languages
    except Exception as e:
        logger.error(f"Failed to fetch languages: {e}")
        return [{"code": "en", "name": "English"}]


def upload_report(file_bytes: bytes, filename: str, language: str) -> dict:
    """Upload a medical report to FastAPI for processing."""
    logger.info(f"Uploading report: filename={filename}, language={language}, size={len(file_bytes)} bytes")
    try:
        files = {"file": (filename, file_bytes)}
        data = {"language": language}
        logger.info(f"Sending POST request to {API_BASE_URL}/api/v1/reports/upload")

        start_time = time.time()
        resp = requests.post(
            f"{API_BASE_URL}/api/v1/reports/upload",
            files=files,
            data=data,
            timeout=120,  # LLM calls can take time
        )
        elapsed = time.time() - start_time
        logger.info(f"Upload response received in {elapsed:.2f}s — status_code={resp.status_code}")

        resp.raise_for_status()
        result = resp.json()
        logger.info(f"Upload result: report_id={result.get('report_id')}, status={result.get('status')}")
        return result
    except requests.Timeout:
        logger.error("Upload request timed out (>120s)")
        return {"status": "failed", "message": "Request timed out. The report may be too large."}
    except requests.ConnectionError:
        logger.error("Cannot connect to FastAPI backend during upload")
        return {"status": "failed", "message": "Cannot connect to backend. Is FastAPI running?"}
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        return {"status": "failed", "message": str(e)}


def fetch_report(report_id: str) -> dict:
    """Fetch processed report from FastAPI."""
    logger.info(f"Fetching report: report_id={report_id}")
    try:
        resp = requests.get(f"{API_BASE_URL}/api/v1/reports/{report_id}", timeout=10)
        resp.raise_for_status()
        result = resp.json()
        logger.info(f"Report fetched: status={result.get('status')}, file_type={result.get('file_type')}")
        return result
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            logger.warning(f"Report not found: {report_id}")
            return {"status": "not_found", "message": "Report not found"}
        logger.error(f"Fetch report HTTP error: {e}")
        return {"status": "error", "message": str(e)}
    except Exception as e:
        logger.error(f"Fetch report failed: {e}")
        return {"status": "error", "message": str(e)}


def translate_to_pure_language(explanation: str, language: str) -> str:
    """Translate mixed-language explanation to pure local language via API."""
    logger.info(f"Requesting pure language translation: language={language}")
    try:
        resp = requests.post(
            f"{API_BASE_URL}/api/v1/translate-pure",
            json={"explanation": explanation, "language": language},
            timeout=60,
        )
        resp.raise_for_status()
        result = resp.json()
        logger.info(f"Translation received: {len(result.get('pure_explanation', ''))} chars")
        return result.get("pure_explanation", explanation)
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        return explanation  # Return original if translation fails


# ---------------------------------------------------------------------------
# Report generation helpers
# ---------------------------------------------------------------------------
DISPLAY_HEIGHT = 500


def build_report_html(report: dict) -> str:
    """Build a styled HTML preview of the report."""
    logger.info("Building HTML preview of the report...")
    explanation = report.get("explanation", "No explanation available.")
    extracted = report.get("extracted_text", "")
    doctor_note = report.get("doctor_note", "Please consult your doctor for further guidance.")
    report_id = report.get("report_id", "N/A")
    file_type = report.get("file_type", "N/A").upper()
    lang_code = report.get("language", "en")
    language = LANGUAGE_NAMES.get(lang_code, lang_code.upper())
    created_at = report.get("created_at", "N/A")

    html_content = f"""
    <html>
    <head>
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 30px; color: #2D3748; background: #FAFBFD; }}
            h1 {{ color: #5B8DB8; border-bottom: 2px solid #5B8DB8; padding-bottom: 8px; }}
            h2 {{ color: #2D3748; margin-top: 24px; }}
            .meta {{ background: #EEF2FA; padding: 12px 16px; border-radius: 8px; margin-bottom: 20px; font-size: 0.9em; color: #4A5568; }}
            .meta span {{ margin-right: 24px; }}
            .explanation {{ background: #F7F9FC; padding: 16px; border-left: 4px solid #5B8DB8; border-radius: 4px; line-height: 1.7; white-space: pre-wrap; color: #2D3748; }}
            .doctor-note {{ background: #EDF7ED; padding: 12px 16px; border-radius: 8px; margin-top: 20px; font-weight: 500; color: #2D6A2E; }}
            .extracted {{ background: #F7F9FC; padding: 14px; border: 1px solid #D6DDE8; border-radius: 4px; white-space: pre-wrap; font-size: 0.85em; max-height: 300px; overflow-y: auto; color: #2D3748; }}
            table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
            th {{ background: #5B8DB8; color: #FFFFFF; padding: 8px 12px; text-align: left; }}
            td {{ border: 1px solid #D6DDE8; padding: 6px 12px; color: #2D3748; }}
            tr:nth-child(even) {{ background: #F0F3F8; }}
            .sev-normal {{ color: #2D6A2E; font-weight: bold; }}
            .sev-border {{ color: #8B6914; font-weight: bold; }}
            .sev-seek   {{ color: #9B2C2C; font-weight: bold; }}
            .footer {{ text-align: center; color: #718096; font-size: 0.8em; margin-top: 40px; border-top: 1px solid #D6DDE8; padding-top: 10px; }}
        </style>
    </head>
    <body>
        <h1>&#x1F3E5; MedSaathi Report</h1>
        <div class="meta">
            <span><b>Report ID:</b> {report_id[:12]}...</span>
            <span><b>File Type:</b> {file_type}</span>
            <span><b>Language:</b> {language}</span>
            <span><b>Date:</b> {created_at}</span>
        </div>
    """

    # Severity table
    severity_data = report.get("severity_data", [])
    if severity_data:
        html_content += """
        <h2>&#x1F52C; Test Results</h2>
        <table>
            <tr><th>Test Name</th><th>Value</th><th>Unit</th><th>Reference</th><th>Severity</th></tr>
        """
        for ent in severity_data:
            sev = ent.get("severity", "NORMAL")
            sev_cls = {"NORMAL": "sev-normal", "BORDERLINE": "sev-border", "SEEK_CARE": "sev-seek"}.get(sev, "")
            sev_label = {"NORMAL": "✅ Normal", "BORDERLINE": "⚠️ Borderline", "SEEK_CARE": "🔴 Seek Care"}.get(sev, sev)
            html_content += (
                f'<tr><td>{ent.get("test_name", "")}</td>'
                f'<td>{ent.get("value", "")}</td>'
                f'<td>{ent.get("unit", "")}</td>'
                f'<td>{ent.get("reference_range", "")}</td>'
                f'<td class="{sev_cls}">{sev_label}</td></tr>'
            )
        html_content += "</table>"

    html_content += f"""
        <h2>&#x1F4CB; Explanation</h2>
        <div class="explanation">{explanation}</div>

        <div class="doctor-note">&#x1F468;&#x200D;&#x2695;&#xFE0F; {doctor_note}</div>

        <h2>&#x1F50D; Extracted Text</h2>
        <div class="extracted">{extracted}</div>

        <div class="footer">MedSaathi &mdash; Making healthcare accessible, one report at a time. | ET GenAI Hackathon &middot; Phase 2</div>
    </body>
    </html>
    """
    logger.info(f"HTML preview built — {len(html_content)} chars")
    return html_content


def generate_docx_bytes(report: dict) -> bytes:
    """Generate a styled DOCX report using python-docx."""
    logger.info("Generating DOCX report via python-docx...")
    try:
        doc = Document()

        # --- Styles ---
        style = doc.styles["Normal"]
        style.font.name = "Calibri"
        style.font.size = Pt(11)

        # --- Title ---
        title = doc.add_heading("MedSaathi Report", level=0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in title.runs:
            run.font.color.rgb = RGBColor(0x5B, 0x8D, 0xB8)

        # --- Metadata ---
        report_id = report.get("report_id", "N/A")
        file_type = report.get("file_type", "N/A").upper()
        lang_code = report.get("language", "en")
        language = LANGUAGE_NAMES.get(lang_code, lang_code.upper())
        created_at = report.get("created_at", "N/A")

        meta_para = doc.add_paragraph()
        meta_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        meta_items = [
            f"Report ID: {report_id[:12]}...",
            f"File Type: {file_type}",
            f"Language: {language}",
            f"Date: {created_at}",
        ]
        for item in meta_items:
            run = meta_para.add_run(item + "    ")
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

        doc.add_paragraph()  # spacer

        # --- Test Results Table ---
        severity_data = report.get("severity_data", [])
        if severity_data:
            doc.add_heading("Test Results", level=1)
            table = doc.add_table(rows=1, cols=5)
            table.style = "Light Grid Accent 1"
            hdr = table.rows[0].cells
            hdr[0].text = "Test Name"
            hdr[1].text = "Value"
            hdr[2].text = "Unit"
            hdr[3].text = "Reference"
            hdr[4].text = "Severity"
            for ent in severity_data:
                row = table.add_row().cells
                row[0].text = ent.get("test_name", "")
                row[1].text = str(ent.get("value", ""))
                row[2].text = ent.get("unit", "")
                row[3].text = ent.get("reference_range", "")
                sev = ent.get("severity", "NORMAL")
                row[4].text = {"NORMAL": "Normal", "BORDERLINE": "Borderline", "SEEK_CARE": "Seek Care"}.get(sev, sev)
            doc.add_paragraph()

        # --- Explanation ---
        doc.add_heading("Explanation", level=1)
        explanation = report.get("explanation", "No explanation available.")
        doc.add_paragraph(explanation)

        # --- Doctor Note ---
        doc.add_paragraph()
        doctor_note = report.get("doctor_note", "Please consult your doctor for further guidance.")
        note_para = doc.add_paragraph()
        run = note_para.add_run(f"Doctor's Note: {doctor_note}")
        run.bold = True
        run.font.color.rgb = RGBColor(0x2E, 0x7D, 0x32)

        # --- Extracted Text ---
        doc.add_heading("Extracted Text", level=1)
        extracted = report.get("extracted_text", "")
        ext_para = doc.add_paragraph(extracted)
        ext_para.style.font.size = Pt(9)

        # --- Footer ---
        doc.add_paragraph()
        footer = doc.add_paragraph(
            "MedSaathi — Making healthcare accessible, one report at a time. | ET GenAI Hackathon · Phase 2"
        )
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in footer.runs:
            run.font.size = Pt(8)
            run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)

        # Write to bytes buffer
        buf = io.BytesIO()
        doc.save(buf)
        buf.seek(0)
        docx_bytes = buf.getvalue()
        logger.info(f"DOCX generated — {len(docx_bytes)} bytes")
        return docx_bytes
    except Exception as e:
        logger.error(f"DOCX generation failed: {e}")
        raise


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main():
    logger.info("=" * 60)
    logger.info("MedSaathi Streamlit app loaded")
    logger.info("=" * 60)

    # --- Page config ---
    st.set_page_config(
        page_title="MedSaathi — AI Health Translator",
        page_icon="🏥",
        layout="wide",
    )

    # --- Header ---
    st.title("🏥 MedSaathi")
    st.subheader("AI Health Translator for Bharat")
    st.caption("Upload your medical report → Get a simple explanation in your language")

    # --- Check backend ---
    logger.info("Step 1: Checking backend connectivity...")
    api_ok = check_api_health()
    if not api_ok:
        st.error(
            "⚠️ Cannot connect to FastAPI backend. "
            "Please start it first:\n\n"
            "```\ncd Application/Backend/FastAPI\n"
            "uvicorn main:app --host 0.0.0.0 --port 8000\n```"
        )
        logger.error("Backend not reachable. Stopping UI render.")
        return

    # --- Sidebar: Supported File Types (at very top) ---
    st.sidebar.markdown("### Supported File Types")
    st.sidebar.markdown(
        "📄 **PDF** (digital & scanned)\n\n"
        "🖼️ **Images** (JPG, PNG, BMP, TIFF, WebP)\n\n"
        "📝 **DOCX** (Word documents)\n\n"
        "🎤 **Audio** (MP3, WAV, OGG, M4A, FLAC)"
    )
    st.sidebar.markdown("---")

    st.sidebar.success("✅ Backend connected")
    logger.info("Step 1 complete: Backend is reachable")

    # --- Sidebar: Language selection ---
    logger.info("Step 2: Loading language options...")
    languages = fetch_languages()
    lang_map = {lang["name"]: lang["code"] for lang in languages}
    selected_lang_name = st.sidebar.selectbox(
        "🌐 Explanation Language",
        options=list(lang_map.keys()),
        index=0,  # default: English
    )
    selected_lang_code = lang_map[selected_lang_name]
    logger.info(f"Step 2 complete: Selected language = {selected_lang_name} ({selected_lang_code})")

    # --- Sidebar: File upload ---
    logger.info("Step 3: Rendering file upload widget...")
    uploaded_file = st.sidebar.file_uploader(
        "📤 Upload your medical report",
        type=SUPPORTED_EXTENSIONS,
        help="Upload a PDF, image, DOCX, or audio file of your medical report",
    )

    # --- Sidebar: Analyze button (right after file uploader) ---
    analyze_clicked = False
    if uploaded_file is not None:
        analyze_clicked = st.sidebar.button("🚀 Analyze Report", type="primary", use_container_width=True)

    # --- Main content: Status placeholder at top ---
    status_placeholder = st.empty()

    if uploaded_file is not None:
        logger.info(f"Step 3 complete: File selected — name={uploaded_file.name}, "
                     f"type={uploaded_file.type}, size={uploaded_file.size} bytes")

        # Track if file changed to reset report state
        current_file_key = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("last_file_key") != current_file_key:
            # New file uploaded - clear current report
            if "current_report" in st.session_state:
                del st.session_state["current_report"]
            st.session_state["last_file_key"] = current_file_key
            st.session_state["audio_played"] = False
            st.session_state["pure_explanation"] = None
            st.session_state["showing_pure"] = False

        # --- Process when button clicked ---
        if analyze_clicked:
            logger.info("Step 4: User clicked 'Analyze Report' button")
            logger.info(f"Step 4: Starting upload — file={uploaded_file.name}, lang={selected_lang_code}")

            with st.spinner("🔄 Processing your report... This may take 15-30 seconds."):
                # Read file bytes
                file_bytes = uploaded_file.getvalue()
                logger.info(f"Step 4a: Read {len(file_bytes)} bytes from uploaded file")

                # Upload to FastAPI
                logger.info("Step 4b: Sending file to FastAPI /reports/upload endpoint...")
                upload_result = upload_report(file_bytes, uploaded_file.name, selected_lang_code)

            if upload_result.get("status") == "completed":
                report_id = upload_result.get("report_id")
                logger.info(f"Step 5: Upload successful — report_id={report_id}")
                logger.info(f"Step 5: Fetching full report from /reports/{report_id}...")

                # Fetch full report
                report = fetch_report(report_id)
                logger.info(f"Step 6: Report fetched — status={report.get('status')}")

                # Store in session state immediately for persistence across reruns
                st.session_state["current_report"] = report
                st.session_state["current_report_id"] = report_id
                st.session_state["current_lang_code"] = selected_lang_code
                st.session_state["current_lang_name"] = selected_lang_name
                # Reset pure language state for new report
                st.session_state["pure_explanation"] = None
                st.session_state["showing_pure"] = False
                logger.info("Step 6: Report stored in session state")

                # Pre-generate TTS audio for all expanders (parallel)
                logger.info("Step 6b: Pre-generating TTS audio for expanders (parallel)...")
                tts_start = time.time()
                explanation_text = report.get("explanation", "")
                
                # 1. Prepare Overall Summary text
                summary_for_tts = ""
                if explanation_text:
                    lines = explanation_text.split("\n")
                    summary_keywords = [
                        "overall summary", "సారాంశం", "మొత్తం సారాంశం",
                        "संक्षेप", "कुल सारांश", "সারসংক্ষেপ", "সামগ্রিক সারাংশ",
                        "সংক্ষিপ্ত সারাংশ", "मुख्य सारांश",
                    ]
                    for i, line in enumerate(lines):
                        clean_line = line.lower().strip().strip("#").strip("*").strip()
                        if any(kw in clean_line for kw in summary_keywords):
                            summary_for_tts = "\n".join(lines[i + 1:]).strip()
                            break
                
                # 2. Prepare Test Results text
                sev_data = report.get("severity_data", [])
                severity_read_text = ""
                if sev_data:
                    severity_read_text = ". ".join(
                        f"{ent.get('test_name', 'Unknown')}: {ent.get('value', '')} {ent.get('unit', '')}, "
                        f"Status {ent.get('severity', 'NORMAL')}, {ent.get('severity_reason', '')}"
                        for ent in sev_data
                    )
                
                # 3. Run all TTS calls in parallel
                lang = selected_lang_code
                with ThreadPoolExecutor(max_workers=3) as tts_executor:
                    future_summary = tts_executor.submit(generate_tts_audio, summary_for_tts, lang) if summary_for_tts else None
                    future_tests = tts_executor.submit(generate_tts_audio, severity_read_text, lang) if severity_read_text else None
                    future_explanation = tts_executor.submit(generate_tts_audio, explanation_text, lang) if explanation_text else None
                    
                    st.session_state["audio_overall_summary"] = future_summary.result() if future_summary else b""
                    st.session_state["audio_test_results"] = future_tests.result() if future_tests else b""
                    st.session_state["audio_explanation"] = future_explanation.result() if future_explanation else b""
                
                tts_elapsed = time.time() - tts_start
                logger.info(f"Step 6b: TTS audio pre-generated in {tts_elapsed:.2f}s (parallel)")

            elif upload_result.get("status") == "failed":
                logger.error(f"Step 5: Processing FAILED — message={upload_result.get('message')}")
                status_placeholder.error(f"❌ Processing failed: {upload_result.get('message', 'Unknown error')}")
            else:
                logger.warning(f"Step 5: Unexpected status — {upload_result}")
                status_placeholder.warning(f"⚠️ Unexpected response: {upload_result}")

    # --- Display current report from session state ---
    if "current_report" in st.session_state and st.session_state["current_report"]:
        report = st.session_state["current_report"]
        report_lang_code = st.session_state.get("current_lang_code", "en")
        report_lang_name = st.session_state.get("current_lang_name", "English")

        # --- Display results ---
        status_placeholder.success("✅ Report analyzed successfully!")
        
        # --- Report type badge ---
        report_type_detail = report.get("report_type_detail", {})
        rt = report_type_detail.get("report_type", "unknown").replace("_", " ").title()
        rt_conf = report_type_detail.get("confidence", "")
        st.markdown(f"**📄 Report Type:** `{rt}` (confidence: {rt_conf})")
        logger.info(f"Step 7: Report type displayed — {rt}")

        # --- Department Recommendation Section ---
        dept_recommendation = report.get("department_recommendation", {})
        recommended_depts = dept_recommendation.get("recommended_departments", [])
        urgency = dept_recommendation.get("urgency", "routine")
        dept_summary = dept_recommendation.get("summary", "")
        
        if recommended_depts:
            # Urgency color coding
            urgency_colors = {
                "routine": "#EDF7ED",  # soft sage green
                "soon": "#FEF9F0",     # soft warm cream
                "urgent": "#FDF0F0"    # soft rose
            }
            urgency_icons = {
                "routine": "🟢",
                "soon": "🟡", 
                "urgent": "🔴"
            }
            urgency_labels = {
                "routine": "Routine Follow-up",
                "soon": "Consult Soon (1-2 weeks)",
                "urgent": "Urgent Consultation (2-3 days)"
            }
            
            bg_color = urgency_colors.get(urgency, "#F0F3F8")
            urgency_icon = urgency_icons.get(urgency, "⚪")
            urgency_label = urgency_labels.get(urgency, "Follow-up Recommended")
            
            st.markdown("### 👨‍⚕️ Recommended Specialist Consultation")
            
            # Urgency badge
            st.markdown(
                f'<div style="background:{bg_color}; padding:10px 15px; border-radius:8px; margin-bottom:15px; color:#2D3748;">'
                f'<b>{urgency_icon} Urgency:</b> {urgency_label}'
                f'</div>',
                unsafe_allow_html=True
            )
            
            # Department recommendations in columns
            num_depts = len(recommended_depts)
            cols = st.columns(min(num_depts, 3))
            
            for idx, dept in enumerate(recommended_depts[:3]):
                with cols[idx]:
                    dept_name = dept.get("department", "General Physician")
                    
                    # Department icons
                    dept_icons = {
                        "General Physician": "🩺",
                        "Cardiologist": "❤️",
                        "Endocrinologist": "🧬",
                        "Hematologist": "🩸",
                        "Nephrologist": "🫁",
                        "Hepatologist": "🫀",
                        "Gastroenterologist": "🫀",
                        "ENT Specialist": "👂",
                        "Orthopedic": "🦴",
                        "Neurologist": "🧠",
                        "Pulmonologist": "🫁",
                        "Dermatologist": "🖐️",
                        "Oncologist": "🔬",
                        "Gynecologist": "👩‍⚕️",
                        "Urologist": "💧",
                        "Pediatrician": "👶",
                        "Ophthalmologist": "👁️",
                        "Infectious Disease Specialist": "🦠",
                        "Rheumatologist": "🦵",
                        "Psychiatrist": "🧠",
                    }
                    icon = dept_icons.get(dept_name, "👨‍⚕️")
                    
                    st.markdown(
                        f'<div style="background:#EEF2FA; padding:15px; border-radius:10px; text-align:center; height:90px; display:flex; flex-direction:column; justify-content:center; border:1px solid #D6DDE8;">'
                        f'<div style="font-size:2em;">{icon}</div>'
                        f'<div style="font-weight:bold; margin:5px 0; color:#2D3748;">{dept_name}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
            
            logger.info(f"Step 7b: Department recommendation displayed — {[d.get('department') for d in recommended_depts]}")
        
        st.markdown("---")

        # Initialize session state for pure language if not exists
        if "pure_explanation" not in st.session_state:
            st.session_state["pure_explanation"] = None
        if "showing_pure" not in st.session_state:
            st.session_state["showing_pure"] = False

        explanation = report.get("explanation", "No explanation available.")
        
        # Determine which explanation to display
        if st.session_state["showing_pure"] and st.session_state["pure_explanation"]:
            display_explanation = st.session_state["pure_explanation"]
        else:
            display_explanation = explanation

        # --- ACTION BUTTONS AT TOP ---
        st.markdown("### 🎯 Quick Actions")
        
        # Dynamic column layout based on language
        if report_lang_code != "en":
            # Non-English: 2 columns (Pure Language, Download)
            action_col1, action_col2 = st.columns(2)
            
            with action_col1:
                # Pure Language Translation Button
                if not st.session_state["showing_pure"]:
                    if st.button(f"🌐 Convert to Pure {report_lang_name}", use_container_width=True, key="btn_pure_lang"):
                        logger.info(f"Step 8a: User requested pure {report_lang_name} translation")
                        with st.spinner(f"🔄 Converting to pure {report_lang_name}..."):
                            pure_text = translate_to_pure_language(explanation, report_lang_code)
                            st.session_state["pure_explanation"] = pure_text
                            st.session_state["showing_pure"] = True
                        st.rerun()
                else:
                    if st.button("🔀 Show Mixed Language", use_container_width=True, key="btn_mixed_lang"):
                        logger.info("Step 8a: User switched back to mixed language")
                        st.session_state["showing_pure"] = False
                        st.rerun()
        else:
            # English: 1 column (Download)
            action_col2, = st.columns(1)
        
        with action_col2:
            # Download as DOCX
            try:
                docx_bytes = generate_docx_bytes(report)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                docx_filename = f"MedSaathi_Report_{ts}.docx"
                st.download_button(
                    label="⬇️ Download Report",
                    data=docx_bytes,
                    file_name=docx_filename,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
                logger.info(f"Step 10: DOCX download button rendered — filename={docx_filename}")
            except Exception as e:
                logger.error(f"Step 10: DOCX generation failed — {e}")
                st.button("⬇️ Download (Error)", disabled=True, use_container_width=True)

        st.markdown("---")

        # --- EXPANDER: Overall Summary (quick glance) ---
        with st.expander("📊 Overall Summary", expanded=True):
            # Speaker button at top-right
            top_col1, top_col2 = st.columns([0.85, 0.15])
            with top_col2:
                play_summary = st.button("🔊", key="tts_overall_summary", help="Read aloud")
            
            # Always extract from the ORIGINAL explanation (not pure translation)
            source_explanation = explanation
            alt_explanation = st.session_state.get("pure_explanation", "") if st.session_state.get("showing_pure") else ""
            
            summary_text = ""
            for source in [source_explanation, alt_explanation]:
                if not source:
                    continue
                lines = source.split("\n")
                summary_keywords = [
                    "overall summary", "సారాంశం", "మొత్తం సారాంశం",
                    "संक्षेप", "कुल सारांश", "সারসংক্ষেপ", "সামগ্রিক সারাংশ",
                    "সংক্ষিপ্ত সারাংশ", "मुख्य सारांश",
                ]
                summary_start_idx = -1
                for i, line in enumerate(lines):
                    clean = line.lower().strip().strip("#").strip("*").strip()
                    for kw in summary_keywords:
                        if kw in clean:
                            summary_start_idx = i
                            break
                
                if summary_start_idx >= 0:
                    summary_text = "\n".join(lines[summary_start_idx + 1:]).strip()
                    break
            
            if summary_text:
                st.markdown(summary_text)

            # Play cached audio
            if play_summary:
                cached_audio = st.session_state.get("audio_overall_summary", b"")
                if cached_audio:
                    st.audio(cached_audio, format="audio/mp3", autoplay=True)
                else:
                    st.caption("No audio available")

            logger.info("Overall summary expander rendered")

        # --- EXPANDER: Test Results & Severity ---
        severity_data = report.get("severity_data", [])
        if severity_data:
            with st.expander("🔬 Test Results & Severity", expanded=False):
                # Speaker button at top-right
                tr_col1, tr_col2 = st.columns([0.85, 0.15])
                with tr_col2:
                    play_test_results = st.button("🔊", key="tts_test_results", help="Read aloud")
                
                logger.info(f"Step 7a: Rendering severity table — {len(severity_data)} entities")

                # Build table data for pandas dataframe
                table_data = []
                for ent in severity_data:
                    sev = ent.get("severity", "NORMAL")
                    badge_icon = {"NORMAL": "✅", "BORDERLINE": "⚠️", "SEEK_CARE": "🔴"}.get(sev, "❓")
                    status_text = {"NORMAL": "Normal", "BORDERLINE": "Borderline", "SEEK_CARE": "Needs Attention"}.get(sev, sev)
                    
                    table_data.append({
                        "Test Name": ent.get("test_name", "Unknown Test"),
                        "Value": ent.get("value", "-"),
                        "Unit": ent.get("unit", "-"),
                        "Reference Range": ent.get("reference_range", "-"),
                        "Status": f"{badge_icon} {status_text}",
                        "Remarks": ent.get("severity_reason", "-")
                    })
                
                df = pd.DataFrame(table_data)
                
                # Style the dataframe based on status
                def highlight_status(row):
                    if "✅" in row["Status"]:
                        return ['background-color: #EDF7ED; color: #2D3748'] * len(row)
                    elif "⚠️" in row["Status"]:
                        return ['background-color: #FEF9F0; color: #2D3748'] * len(row)
                    elif "🔴" in row["Status"]:
                        return ['background-color: #FDF0F0; color: #2D3748'] * len(row)
                    return ['color: #2D3748'] * len(row)
                
                styled_df = df.style.apply(highlight_status, axis=1)
                
                st.dataframe(
                    styled_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Test Name": st.column_config.TextColumn("Test Name", width="medium"),
                        "Value": st.column_config.TextColumn("Value", width="small"),
                        "Unit": st.column_config.TextColumn("Unit", width="small"),
                        "Reference Range": st.column_config.TextColumn("Reference Range", width="medium"),
                        "Status": st.column_config.TextColumn("Status", width="medium"),
                        "Remarks": st.column_config.TextColumn("Remarks", width="large"),
                    }
                )
                logger.info("Step 7a: Severity table rendered")

                # Play cached audio
                if play_test_results:
                    cached_audio = st.session_state.get("audio_test_results", b"")
                    if cached_audio:
                        st.audio(cached_audio, format="audio/mp3", autoplay=True)
                    else:
                        st.caption("No audio available")

        # --- EXPANDER: Explanation ---
        with st.expander("📋 Detailed Explanation", expanded=False):
            # Speaker button at top-right
            exp_col1, exp_col2 = st.columns([0.85, 0.15])
            with exp_col2:
                play_explanation = st.button("🔊", key="tts_explanation", help="Read aloud")
            
            # Show current explanation (mixed or pure)
            st.markdown(display_explanation)
            logger.info(f"Step 8: Explanation displayed ({len(display_explanation)} chars)")

            # Doctor note
            st.info(f"👨‍⚕️ {report.get('doctor_note', 'Please consult your doctor.')}")
            logger.info("Step 8: Doctor note displayed")

            # Play cached audio
            if play_explanation:
                cached_audio = st.session_state.get("audio_explanation", b"")
                if cached_audio:
                    st.audio(cached_audio, format="audio/mp3", autoplay=True)
                else:
                    st.caption("No audio available")

        # --- EXPANDER: Report Preview ---
        with st.expander("👁️ Report Preview (HTML)", expanded=False):
            logger.info("Step 9: Building report preview...")
            html_content = build_report_html(report)
            preview_container = st.container(height=DISPLAY_HEIGHT)
            with preview_container:
                st_html(html_content, height=DISPLAY_HEIGHT - 40, scrolling=True)
            logger.info("Step 9: Report preview rendered in container")

        # --- EXPANDER: Report Details (Commented out - not removed) ---
        # with st.expander("ℹ️ Report Details", expanded=False):
        #     meta_col1, meta_col2, meta_col3 = st.columns(3)
        #     meta_col1.metric("Report ID", report.get("report_id", "N/A")[:12] + "...")
        #     meta_col2.metric("File Type", report.get("file_type", "N/A").upper())
        #     lang_code_display = report.get("language", "N/A")
        #     meta_col3.metric("Language", LANGUAGE_NAMES.get(lang_code_display, lang_code_display.upper()))
        #     st.caption(f"Created at: {report.get('created_at', 'N/A')}")
        #     logger.info("Step 11: Report metadata section rendered")

        # Store in session for re-access (also keep last_report for previous report section)
        st.session_state["last_report_id"] = st.session_state.get("current_report_id")
        st.session_state["last_report"] = report
        logger.info("Step 12: Report stored in session state")

    # --- Previous report section ---
    if "last_report_id" in st.session_state and "current_report" not in st.session_state:
        logger.info("Rendering 'Previous Report' section from session state")
        with st.expander("📂 View Previous Report"):
            prev = st.session_state.get("last_report", {})
            st.markdown(f"**Report ID:** `{prev.get('report_id', 'N/A')}`")
            st.markdown(f"**Status:** {prev.get('status', 'N/A')}")
            lang_code = prev.get('language', 'N/A')
            lang_display = LANGUAGE_NAMES.get(lang_code, lang_code)
            st.markdown(f"**Language:** {lang_display}")
            if prev.get("explanation"):
                st.markdown("**Explanation:**")
                st.markdown(prev["explanation"])

    # --- Footer ---
    st.markdown(
        "<div style='text-align: center; color: #718096; font-size: 0.85em;'>"
        "MedSaathi — Making healthcare accessible, one report at a time. "
        "| ET GenAI Hackathon · Phase 2"
        "</div>",
        unsafe_allow_html=True,
    )
    logger.info("Page render complete")


if __name__ == "__main__":
    main()
