"""
MedSaathi - File Utilities
Handles text extraction from various file types:
  - PDF (digital text via pypdf, scanned via Vision LLM)
  - DOCX (text + embedded images via pypandoc + Vision LLM)
  - Images (JPG/PNG → Vision LLM)
  - Audio (MP3/WAV/OGG → SpeechRecognition)

Adapted from sample_files/utils/file_utils.py for FastAPI usage.
"""

import os
import io
import logging
import uuid
import base64
from datetime import datetime
from typing import Tuple, Optional

import pymupdf                        # PyMuPDF - PDF text + image extraction
from pypdf import PdfReader            # Digital PDF text extraction
import pypandoc                        # DOCX → markdown
import docx                            # DOCX image handling
from PIL import Image
from pydub import AudioSegment
import speech_recognition as sr

import llm as llm_module               # our llm.py in same folder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "uploads")
AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "static", "audio")

SUPPORTED_FILE_TYPES = {
    "pdf": [".pdf"],
    "image": [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"],
    "docx": [".docx"],
    "audio": [".mp3", ".wav", ".ogg", ".m4a", ".flac"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ensure_dirs():
    """Create upload and audio directories if they don't exist."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(AUDIO_DIR, exist_ok=True)


def save_upload(file_bytes: bytes, original_filename: str) -> str:
    """Save uploaded bytes to disk with a unique name. Returns the saved file path."""
    ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_name = f"{ts}_{uuid.uuid4().hex[:8]}_{original_filename}"
    file_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(file_path, "wb") as f:
        f.write(file_bytes)
    logger.info(f"File saved: {file_path}")
    return file_path


def detect_file_type(filename: str) -> str:
    """Return the category: 'pdf', 'image', 'docx', 'audio' or raise ValueError."""
    ext = os.path.splitext(filename.lower())[1]
    for category, extensions in SUPPORTED_FILE_TYPES.items():
        if ext in extensions:
            return category
    raise ValueError(f"Unsupported file type: {ext}")


# ---------------------------------------------------------------------------
# PDF Extraction
# ---------------------------------------------------------------------------
def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF.
    1. Try digital text extraction via pypdf.
    2. If pages yield little/no text, fall back to Vision LLM on page images.
    """
    # --- Attempt 1: Digital text via pypdf ---
    reader = PdfReader(file_path)
    pages_text = []
    image_pages = []

    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if len(text) > 50:  # meaningful text found
            pages_text.append(text)
        else:
            image_pages.append(i)

    # --- Attempt 2: Scanned / image-heavy pages via PyMuPDF + Vision LLM ---
    if image_pages:
        doc = pymupdf.open(file_path, filetype="pdf")
        for page_num in image_pages:
            page = doc[page_num]
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            text = _image_bytes_to_text(img_bytes)
            pages_text.insert(page_num, text)
        doc.close()

    return "\n\n".join(pages_text)


# ---------------------------------------------------------------------------
# Image Extraction (standalone image files)
# ---------------------------------------------------------------------------
def extract_text_from_image(file_path: str) -> str:
    """Send image to Vision LLM and get extracted text."""
    with open(file_path, "rb") as f:
        img_bytes = f.read()
    return _image_bytes_to_text(img_bytes)


# ---------------------------------------------------------------------------
# DOCX Extraction
# ---------------------------------------------------------------------------
def extract_text_from_docx(file_path: str) -> str:
    """
    Extract text from DOCX.
    - Uses pypandoc for main text/markdown conversion.
    - Extracts embedded images and sends them to Vision LLM.
    """
    # Main text via pypandoc
    main_text = pypandoc.convert_file(file_path, to="markdown", format="docx")

    # Embedded images via python-docx
    doc = docx.Document(file_path)
    image_rels = {
        rel.rId: rel.target_part
        for rel in doc.part.rels.values()
        if "image" in rel.target_ref
    }

    image_texts = []
    for rel_id, img_part in image_rels.items():
        try:
            text = _image_bytes_to_text(img_part.blob)
            image_texts.append(text)
        except Exception as e:
            logger.warning(f"Failed to extract image {rel_id} from DOCX: {e}")

    if image_texts:
        main_text += "\n\n--- Embedded Image Content ---\n" + "\n\n".join(image_texts)

    return main_text


# ---------------------------------------------------------------------------
# Audio Extraction
# ---------------------------------------------------------------------------
def extract_text_from_audio(file_path: str) -> str:
    """
    Transcribe audio file to text using SpeechRecognition (Google Web API - free).
    Converts to WAV first if needed, then chunks large files.
    """
    ext = os.path.splitext(file_path.lower())[1]

    # Convert non-WAV to WAV
    if ext != ".wav":
        audio = AudioSegment.from_file(file_path)
        wav_path = file_path + ".wav"
        audio.export(wav_path, format="wav")
    else:
        wav_path = file_path

    recognizer = sr.Recognizer()
    audio_seg = AudioSegment.from_wav(wav_path)
    duration_ms = len(audio_seg)

    # Chunk into 30-second segments for reliability
    chunk_ms = 30_000
    transcripts = []

    for start in range(0, duration_ms, chunk_ms):
        chunk = audio_seg[start:start + chunk_ms]
        chunk_path = wav_path + f"_chunk_{start}.wav"
        chunk.export(chunk_path, format="wav")

        with sr.AudioFile(chunk_path) as source:
            audio_data = recognizer.record(source)
            try:
                text = recognizer.recognize_google(audio_data)
                transcripts.append(text)
            except sr.UnknownValueError:
                transcripts.append("[inaudible]")
            except sr.RequestError as e:
                logger.error(f"Speech recognition API error: {e}")
                transcripts.append("[transcription error]")

        # Clean up chunk file
        os.remove(chunk_path)

    # Clean up temp wav if we created one
    if ext != ".wav" and os.path.exists(wav_path):
        os.remove(wav_path)

    return " ".join(transcripts)


# ---------------------------------------------------------------------------
# Vision LLM helper (shared)
# ---------------------------------------------------------------------------
def _image_bytes_to_text(img_bytes: bytes) -> str:
    """Send image bytes to Vision LLM for medical report text extraction."""
    image_b64 = llm_module.PP_Utils.prepare_image("bytes", img_bytes, image_type="png")
    prompt = (
        "Extract ALL text from this medical report image exactly as written. "
        "Preserve the structure: test names, values, units, reference ranges, "
        "patient info, and lab details. Return the text in a clean, structured format."
    )
    return llm_module.PP_Utils.image_to_text(image=image_b64, user_text=prompt)


# ---------------------------------------------------------------------------
# Unified router - THE MAIN FUNCTION FastAPI will call
# ---------------------------------------------------------------------------
def extract_text(file_path: str, original_filename: str) -> dict:
    """
    Master router: detect file type and extract text accordingly.

    Returns:
        {
            "file_type": "pdf" | "image" | "docx" | "audio",
            "extracted_text": "...",
            "file_path": "/path/to/saved/file"
        }
    """
    file_type = detect_file_type(original_filename)

    if file_type == "pdf":
        text = extract_text_from_pdf(file_path)
    elif file_type == "image":
        text = extract_text_from_image(file_path)
    elif file_type == "docx":
        text = extract_text_from_docx(file_path)
    elif file_type == "audio":
        text = extract_text_from_audio(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")

    return {
        "file_type": file_type,
        "extracted_text": text,
        "file_path": file_path,
    }
