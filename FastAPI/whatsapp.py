"""
MedSaathi — WhatsApp Integration via Twilio
Handles incoming WhatsApp messages (text, images, documents, audio)
and sends back medical report analysis results.

Flow:
  1. User sends medical report (photo/PDF/audio) on WhatsApp
  2. Twilio webhook → our FastAPI endpoint
  3. Download media → extract text → run agent pipeline
  4. Reply with: summary text + voice note + DOCX attachment
"""

import os
import io
import logging
import tempfile
import uuid
import re
import requests as http_requests
from datetime import datetime

from twilio.rest import Client
from twilio.twiml.messaging_response import MessagingResponse
from twilio.base.exceptions import TwilioRestException
from gtts import gTTS

import file_Utilis as file_utils
import agents as agents_module

logger = logging.getLogger("medsaathi.whatsapp")

# ---------------------------------------------------------------------------
# Twilio config (loaded from .env)
# ---------------------------------------------------------------------------
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_WHATSAPP_NUMBER = os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")

# Public base URL for media links (optional). If not set, we try ngrok local API.
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").strip()

STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "static")
STATIC_AUDIO_DIR = os.path.join(STATIC_DIR, "audio")
os.makedirs(STATIC_AUDIO_DIR, exist_ok=True)

# Language detection from first message
LANGUAGE_TRIGGERS = {
    "telugu": "te",
    "తెలుగు": "te",
    "hindi": "hi",
    "हिंदी": "hi",
    "हिन्दी": "hi",
    "bengali": "bn",
    "bangla": "bn",
    "বাংলা": "bn",
    "english": "en",
}

# Default language per user (in-memory, resets on restart)
user_language: dict[str, str] = {}


def get_twilio_client() -> Client:
    """Get Twilio client (lazy init)."""
    if not TWILIO_ACCOUNT_SID or not TWILIO_AUTH_TOKEN:
        raise ValueError("Twilio credentials not configured. Set TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN in .env")
    return Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)


def download_media(media_url: str) -> tuple[bytes, str]:
    """Download media from Twilio URL with authentication."""
    response = http_requests.get(
        media_url,
        auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN),
        timeout=60,
    )
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    return response.content, content_type


def content_type_to_extension(content_type: str) -> str:
    """Map content type to file extension."""
    mapping = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "audio/ogg": ".ogg",
        "audio/mpeg": ".mp3",
        "audio/mp4": ".m4a",
        "audio/amr": ".amr",
    }
    return mapping.get(content_type, ".bin")


def extract_summary(explanation: str) -> str:
    """Extract the Overall Summary section from explanation."""
    lines = explanation.split("\n")
    summary_keywords = [
        "overall summary", "సారాంశం", "మొత్తం సారాంశం",
        "संक्षेप", "कुल सारांश", "সারসংক্ষেপ", "সামগ্রিক সারাংশ",
    ]
    for i, line in enumerate(lines):
        clean = line.lower().strip().strip("#").strip("*").strip()
        if any(kw in clean for kw in summary_keywords):
            return "\n".join(lines[i + 1:]).strip()
    # Fallback: return first 1000 chars
    return explanation[:1000]


def _cleanup_markdown_text(text: str) -> str:
    """Remove markdown formatting symbols from generated content."""
    if not text:
        return ""

    cleaned = text
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("**", "")
    cleaned = cleaned.replace("__", "")
    cleaned = cleaned.replace("*", "")
    cleaned = cleaned.replace("_", "")
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _prepare_text_for_tts(text: str) -> str:
    """Prepare text for TTS by removing markdown and replacing emojis with words."""
    cleaned = _cleanup_markdown_text(text)
    cleaned = cleaned.replace("✅", " normal ")
    cleaned = cleaned.replace("⚠️", " alert ")
    cleaned = cleaned.replace("🔴", " urgent ")
    cleaned = cleaned.replace("👨‍⚕️", " doctor ")
    cleaned = cleaned.replace("📋", " ")
    cleaned = cleaned.replace("📝", " ")
    cleaned = cleaned.replace("⚕️", " important ")
    cleaned = cleaned.replace("🎧", " ")
    cleaned = cleaned.replace("\u200d", "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def format_whatsapp_reply(pipeline_result: dict, language: str) -> str:
    """Format the pipeline result into a clean WhatsApp analysis message (max 4096 chars)."""
    report_type = pipeline_result.get("report_type", {}).get("report_type", "medical report")
    explanation = pipeline_result.get("explanation", "")
    doctor_note = pipeline_result.get("doctor_note", "Please consult your doctor.")
    dept_rec = pipeline_result.get("department_recommendation", {})
    departments = dept_rec.get("recommended_departments", [])
    urgency = dept_rec.get("urgency", "routine")
    severity_data = pipeline_result.get("severity_data", [])
    imaging_analysis = pipeline_result.get("imaging_analysis")

    parts = []
    parts.append("🏥 *MedSaathi Report Analysis*")
    parts.append(f"📄 Report Type: {report_type.replace('_', ' ').title()}")
    parts.append("")

    # ── IMAGING SECTION (ECG / X-Ray / MRI / CT / Ultrasound / Echo) ──────
    if imaging_analysis:
        study_desc = imaging_analysis.get("study_description", "Imaging Study")
        img_severity = imaging_analysis.get("severity", "BORDERLINE")
        impression = imaging_analysis.get("impression", "")
        key_findings = imaging_analysis.get("key_findings", [])
        red_flags = imaging_analysis.get("red_flags", [])
        patient_exp = imaging_analysis.get("patient_explanation", "")

        severity_icons = {"NORMAL": "✅", "BORDERLINE": "⚠️", "SEEK_CARE": "🔴"}
        sev_icon = severity_icons.get(img_severity, "⚠️")

        parts.append(f"🔬 *Study:* {study_desc}")
        parts.append(f"{sev_icon} *Overall:* {img_severity.replace('_', ' ').title()}")
        parts.append("")

        # Red flags first — most critical info
        if red_flags:
            parts.append("🚨 *Urgent Findings:*")
            for flag in red_flags[:4]:
                parts.append(f"  🔴 {flag}")
            parts.append("")

        # Key findings (top 6 to stay within limits)
        if key_findings:
            parts.append("🔍 *Key Findings:*")
            for finding in key_findings[:6]:
                parts.append(f"  • {finding}")
            parts.append("")

        # Radiologist impression
        if impression:
            parts.append("📝 *Impression:*")
            # Truncate to 600 chars
            imp = impression if len(impression) <= 600 else impression[:597] + "..."
            parts.append(imp)
            parts.append("")

        # Plain-language explanation for patient
        if patient_exp:
            parts.append("💬 *What this means for you:*")
            exp = patient_exp if len(patient_exp) <= 800 else patient_exp[:797] + "..."
            parts.append(exp)
            parts.append("")

    # ── DEPARTMENT RECOMMENDATION ──────────────────────────────────────────
    if departments:
        urgency_icons = {"routine": "🟢", "soon": "🟡", "urgent": "🔴"}
        urgency_labels = {"routine": "Routine", "soon": "Consult Soon", "urgent": "Urgent"}
        urgency_icon = urgency_icons.get(urgency, "⚪")
        urgency_label = urgency_labels.get(urgency, "Follow-up")

        parts.append(f"{urgency_icon} *URGENCY: {urgency_label}*")
        parts.append("")
        parts.append("👨‍⚕️ *Recommended Specialists:*")
        for dept in departments[:3]:
            dept_name = dept.get("department", "General Physician") if isinstance(dept, dict) else dept
            parts.append(f"  • {dept_name}")
        parts.append("")

    # ── LAB TEST SEVERITY SUMMARY (non-imaging reports) ───────────────────
    if severity_data and not imaging_analysis:
        normal = sum(1 for t in severity_data if t.get("severity") == "NORMAL")
        borderline = sum(1 for t in severity_data if t.get("severity") == "BORDERLINE")
        seek_care = sum(1 for t in severity_data if t.get("severity") == "SEEK_CARE")

        parts.append(f"📊 *Test Results Summary:* {len(severity_data)} tests analyzed")
        parts.append(f"  ✅ Normal: {normal}")
        if borderline > 0:
            parts.append(f"  ⚠️ Borderline: {borderline}")
        if seek_care > 0:
            parts.append(f"  🔴 Need Attention: {seek_care}")
        parts.append("")

    # ── LAB EXPLANATION / OVERALL SUMMARY (non-imaging) ───────────────────
    if explanation and not imaging_analysis:
        parts.append("📋 *Analysis & Findings:*")
        summary = extract_summary(explanation)
        summary = _cleanup_markdown_text(summary)
        if len(summary) > 2000:
            summary = summary[:2000] + "\n\n[Full report truncated - Please consult your doctor]"
        parts.append(summary)
        parts.append("")

    # ── FINAL NOTE ─────────────────────────────────────────────────────────
    parts.append(f"⚕️ *Important:* _{doctor_note}_")

    message = "\n".join(parts)

    # WhatsApp limit is 4096 chars
    if len(message) > 4000:
        message = message[:3990] + "\n\n_...Report truncated due to length_"

    return message


def generate_voice_note(text: str, language: str) -> bytes:
    """Generate MP3 voice note for WhatsApp."""
    gtts_lang = {"en": "en", "te": "te", "hi": "hi", "bn": "bn"}.get(language, "en")
    try:
        tts = gTTS(text=text, lang=gtts_lang, slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        logger.error(f"Voice note generation failed: {e}")
        return b""


def _resolve_public_base_url() -> str:
    """Resolve public base URL for serving static media (env first, then ngrok API)."""
    if PUBLIC_BASE_URL:
        return PUBLIC_BASE_URL.rstrip("/")

    try:
        res = http_requests.get("http://127.0.0.1:4040/api/tunnels", timeout=3)
        res.raise_for_status()
        tunnels = res.json().get("tunnels", [])
        for t in tunnels:
            if t.get("proto") == "https" and t.get("public_url"):
                return t["public_url"].rstrip("/")
        for t in tunnels:
            if t.get("public_url"):
                return t["public_url"].rstrip("/")
    except Exception as e:
        logger.warning(f"[WhatsApp] Could not resolve ngrok public URL automatically: {e}")

    return ""


def _save_voice_note_and_get_url(audio_bytes: bytes, sender: str, language: str) -> str:
    """Save MP3 to static/audio and return public URL accessible by Twilio."""
    if not audio_bytes:
        return ""

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sender_tag = sender.replace("whatsapp:", "").replace("+", "").replace(":", "_")
    filename = f"voice_{ts}_{sender_tag}_{language}_{uuid.uuid4().hex[:8]}.mp3"
    file_path = os.path.join(STATIC_AUDIO_DIR, filename)

    with open(file_path, "wb") as f:
        f.write(audio_bytes)

    base_url = _resolve_public_base_url()
    if not base_url:
        logger.warning("[WhatsApp] Public base URL unavailable; cannot send voice media URL")
        return ""

    media_url = f"{base_url}/static/audio/{filename}"
    logger.info(f"[WhatsApp] Voice media URL ready: {media_url}")
    return media_url


def send_whatsapp_message(to: str, body: str):
    """Send a text message via WhatsApp."""
    client = get_twilio_client()
    try:
        msg = client.messages.create(
            from_=TWILIO_WHATSAPP_NUMBER,
            to=to,
            body=body,
        )
        logger.info(
            f"[WhatsApp] Message queued to {to} "
            f"(sid={msg.sid}, status={msg.status}, chars={len(body)})"
        )
        if getattr(msg, "error_code", None):
            logger.warning(f"[WhatsApp] Twilio message warning: code={msg.error_code}, msg={msg.error_message}")
        return msg
    except TwilioRestException as e:
        logger.error(f"[WhatsApp] Twilio send failed to {to}: code={getattr(e, 'code', 'n/a')} msg={str(e)}")
        return None


def send_whatsapp_media(to: str, media_url: str, body: str = ""):
    """Send a media message (audio/document) via WhatsApp."""
    client = get_twilio_client()
    try:
        msg = client.messages.create(
            from_=TWILIO_WHATSAPP_NUMBER,
            to=to,
            body=body,
            media_url=[media_url],
        )
        logger.info(f"[WhatsApp] Media queued to {to}: sid={msg.sid}, status={msg.status}, media={media_url}")
        return msg
    except TwilioRestException as e:
        logger.error(f"[WhatsApp] Twilio media send failed to {to}: code={getattr(e, 'code', 'n/a')} msg={str(e)}")
        return None


def get_welcome_message() -> str:
    """Return the welcome/language selection message."""
    return (
        "🏥 *Welcome to MedSaathi!*\n"
        "AI Health Translator for Bharat\n\n"
        "Please choose your language:\n"
        "1️⃣ English - type *english*\n"
        "2️⃣ తెలుగు - type *telugu*\n"
        "3️⃣ हिंदी - type *hindi*\n"
        "4️⃣ বাংলা - type *bengali*\n\n"
        "Or just send your medical report (photo/PDF/audio) directly!\n"
        "Default language: English"
    )


def get_language_name(code: str) -> str:
    """Get display name for language code."""
    return {"en": "English", "te": "Telugu", "hi": "Hindi", "bn": "Bengali"}.get(code, "English")


async def handle_incoming_message(form_data: dict) -> str:
    """
    Process an incoming WhatsApp message from Twilio webhook.
    
    Args:
        form_data: The form data from Twilio webhook POST
    
    Returns:
        TwiML response string
    """
    sender = form_data.get("From", "")
    body = form_data.get("Body", "").strip()
    num_media = int(form_data.get("NumMedia", "0"))

    logger.info(f"[WhatsApp] Incoming from {sender}: body='{body[:100]}', media={num_media}")

    # --- Handle greeting / language selection ---
    body_lower = body.lower().strip()

    if body_lower in ("hi", "hello", "hey", "start", "menu", "help"):
        return _twiml_reply(get_welcome_message())

    # Language selection
    if body_lower in LANGUAGE_TRIGGERS:
        lang_code = LANGUAGE_TRIGGERS[body_lower]
        user_language[sender] = lang_code
        lang_name = get_language_name(lang_code)
        return _twiml_reply(
            f"✅ Language set to *{lang_name}*\n\n"
            f"Now send your medical report (photo, PDF, or audio) and I'll analyze it for you! 📤"
        )

    # --- Handle media (report upload) ---
    if num_media > 0:
        media_url = form_data.get("MediaUrl0", "")
        media_type = form_data.get("MediaContentType0", "")
        language = user_language.get(sender, "en")

        if not media_url:
            return _twiml_reply("⚠️ Could not receive your file. Please try again.")

        # Send processing acknowledgment
        ack_msg = send_whatsapp_message(sender, f"📋 Received your report! Analyzing... ⏳\nLanguage: {get_language_name(language)}")
        if ack_msg is None:
            logger.warning("[WhatsApp] Could not send processing acknowledgment; Twilio send failed")

        try:
            # Download media
            logger.info(f"[WhatsApp] Downloading media: {media_type}")
            file_bytes, content_type = download_media(media_url)

            # Save to temp file
            ext = content_type_to_extension(content_type or media_type)
            filename = f"whatsapp_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
            saved_path = file_utils.save_upload(file_bytes, filename)

            # Extract text
            logger.info(f"[WhatsApp] Extracting text from {filename}...")
            extraction = file_utils.extract_text(saved_path, filename)
            extracted_text = extraction.get("extracted_text", "")
            file_type = extraction.get("file_type", "")

            # Build image_b64 for imaging files so the Vision LLM can analyse the actual image
            image_b64 = None
            if file_type == "image":
                import base64 as _b64, mimetypes as _mime
                detected_mime = content_type or _mime.guess_type(filename)[0] or "image/jpeg"
                image_b64 = f"data:{detected_mime};base64,{_b64.b64encode(file_bytes).decode('utf-8')}"
                logger.info(f"[WhatsApp] Image prepared for Vision LLM ({len(file_bytes)} bytes, mime={detected_mime})")

            # For pure image files the OCR text may be minimal — that is fine for the
            # imaging agent which analyses the pixel data directly via Vision LLM.
            # Only reject if there's genuinely nothing to work with AND it's not an image.
            is_imaging_file = file_type == "image" or any(
                kw in filename.lower() for kw in ["ecg", "xray", "x-ray", "mri", "ct", "echo", "usg"]
            )
            if not extracted_text or len(extracted_text.strip()) < 10:
                if not is_imaging_file:
                    send_whatsapp_message(sender, "⚠️ Could not read any text from your report. Please send a clearer photo or a digital PDF.")
                    return _twiml_reply("")
                else:
                    logger.info(f"[WhatsApp] Image file with minimal OCR text — proceeding with Vision LLM analysis")

            # Run pipeline (imaging agent auto-activated when image_b64 is set)
            logger.info(f"[WhatsApp] Running agent pipeline (lang={language}, has_image={image_b64 is not None})...")
            pipeline_result = agents_module.run_agent_pipeline(
                extracted_text=extracted_text,
                language=language,
                image_b64=image_b64,
                original_filename=filename,
            )

            # Format and send reply
            reply_text = format_whatsapp_reply(pipeline_result, language)
            if language != "en":
                reply_text += (
                    f"\n\n📝 Want this in pure {get_language_name(language)}? "
                    f"Reply *pure*."
                )
            send_whatsapp_message(sender, reply_text)
            logger.info(f"[WhatsApp] Report analysis sent to {sender}")
            
            # Store the report for later use (pure language translation)
            if not hasattr(handle_incoming_message, "last_reports"):
                handle_incoming_message.last_reports = {}
            handle_incoming_message.last_reports[sender] = pipeline_result

            # Generate and send voice explanation if not English
            if language != "en":
                logger.info(f"[WhatsApp] Generating voice explanation for language={language}...")
                explanation = pipeline_result.get("explanation", "")

                # Clean text for TTS - remove markdown symbols and replace emojis.
                clean_explanation = _prepare_text_for_tts(explanation)
                
                try:
                    audio_bytes = generate_voice_note(clean_explanation[:2000], language)  # Limit to 2000 chars for TTS
                    if audio_bytes and len(audio_bytes) > 0:
                        logger.info(f"[WhatsApp] Voice note generated — {len(audio_bytes)} bytes")
                        media_url = _save_voice_note_and_get_url(audio_bytes, sender, language)
                        if media_url:
                            send_whatsapp_media(
                                sender,
                                media_url=media_url,
                                body="🎧 Voice explanation",
                            )
                            logger.info(f"[WhatsApp] Voice explanation sent to {sender}")
                        else:
                            logger.warning(f"[WhatsApp] Voice generated but media URL unavailable for {sender}")
                    else:
                        logger.warning("[WhatsApp] Voice generation returned empty")
                except Exception as e:
                    logger.error(f"[WhatsApp] Voice generation failed: {e}")

            return _twiml_reply("")

        except Exception as e:
            logger.error(f"[WhatsApp] Processing failed: {e}", exc_info=True)
            send_whatsapp_message(sender, f"❌ Sorry, I couldn't process your report. Error: {str(e)[:200]}\n\nPlease try again.")
            return _twiml_reply("")

    # --- Handle plain text (no media) ---
    if body_lower:
        language = user_language.get(sender, "en")
        
        # Check if user asked for pure language translation
        if body_lower == "pure":
            # Check if we have a last report for this user
            if hasattr(handle_incoming_message, "last_reports") and sender in handle_incoming_message.last_reports:
                logger.info(f"[WhatsApp] User requested pure language translation for {sender}")
                last_pipeline_result = handle_incoming_message.last_reports[sender]
                
                try:
                    # Get explanation and translate to pure language
                    explanation = last_pipeline_result.get("explanation", "")
                    pure_explanation = agents_module.translate_to_pure_language(explanation, language)

                    # Keep pure explanation detailed but within WhatsApp-safe cap.
                    max_body_length = 1400
                    pure_explanation = agents_module.fit_explanation_for_whatsapp(
                        explanation=pure_explanation,
                        language=language,
                        max_chars=max_body_length,
                    )
                    pure_explanation = _cleanup_markdown_text(pure_explanation)
                    
                    # Format and send pure language reply
                    pure_reply = f"📝 *Pure {get_language_name(language)} Explanation:*\n\n{pure_explanation}"
                    send_whatsapp_message(sender, pure_reply)
                    
                    # Send voice note for pure explanation
                    if language != "en":
                        logger.info(f"[WhatsApp] Generating voice for pure explanation...")
                        clean_explanation = _prepare_text_for_tts(pure_explanation)
                        audio_bytes = generate_voice_note(clean_explanation[:2000], language)
                        if audio_bytes and len(audio_bytes) > 0:
                            logger.info(f"[WhatsApp] Pure language voice note generated — {len(audio_bytes)} bytes")
                            media_url = _save_voice_note_and_get_url(audio_bytes, sender, language)
                            if media_url:
                                send_whatsapp_media(
                                    sender,
                                    media_url=media_url,
                                    body="🎧 Pure language voice explanation",
                                )
                            else:
                                logger.warning(f"[WhatsApp] Pure voice generated but media URL unavailable for {sender}")
                    
                    logger.info(f"[WhatsApp] Pure language explanation sent to {sender}")
                    return _twiml_reply("")
                except Exception as e:
                    logger.error(f"[WhatsApp] Pure language translation failed: {e}")
                    send_whatsapp_message(sender, f"❌ Sorry, couldn't generate pure language version. Error: {str(e)[:100]}")
                    return _twiml_reply("")
            else:
                send_whatsapp_message(sender, "⚠️ No previous report found. Please send a medical report first.")
                return _twiml_reply("")
        
        return _twiml_reply(
            f"👋 Please send your medical report as a *photo*, *PDF*, or *audio message*.\n\n"
            f"Your current language: *{get_language_name(language)}*\n"
            f"To change language, type: *english*, *telugu*, *hindi*, or *bengali*"
        )

    return _twiml_reply("")


def _twiml_reply(message: str) -> str:
    """Create a TwiML response with a message."""
    resp = MessagingResponse()
    if message:
        resp.message(message)
    return str(resp)