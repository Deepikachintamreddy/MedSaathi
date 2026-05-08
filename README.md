# MedSaathi

FastAPI-based WhatsApp bot that analyzes medical reports (lab reports, prescriptions, and imaging such as ECG/X-ray/CT/MRI/USG) and replies with patient-friendly explanations in multiple languages.

## Features

- WhatsApp webhook integration (Twilio)
- Multi-language replies (English, Telugu, Hindi, Bengali)
- Optional `pure` mode (pure local-language explanation)
- Imaging/radiology flow (ECG/X-ray/CT/MRI/USG/Echo) via vision-capable LLM
- Optional voice note replies (TTS → MP3 → WhatsApp media)

## Repo structure

```
MedSaathi/
	FastAPI/
		main.py
		app.py
		whatsapp.py
		agents.py
		llm.py
		file_Utilis.py
		requirements.txt
	.env                # ignored by git
	.gitignore
	README.md
	med/                # virtual environment (ignored by git)
```

## Prerequisites

- Python 3.10+ (3.12 works)
- A Twilio account with WhatsApp enabled
- Azure OpenAI deployment(s) (text + vision, if you want imaging)
- ngrok (for local webhook testing)
- FFmpeg (only required for voice/audio features)

## Setup (Windows)

### 1) Create and activate venv

From the repo root (`MedSaathi/`):

```powershell
python -m venv med
\med\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r .\FastAPI\requirements.txt
```

### 3) Create `.env`

Create `MedSaathi/.env` and add (example keys):

```env
# Azure OpenAI
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-15-preview

# Twilio WhatsApp
TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_PHONE_NUMBER=whatsapp:+14155238886

# Optional
NGROK_AUTH_TOKEN=
LOG_LEVEL=INFO
```

Note: `.env` is ignored by git (see `.gitignore`).

## Run locally

### 1) Start the FastAPI server

From the repo root (`MedSaathi/`):

```powershell
\med\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8001 --reload --app-dir .\FastAPI
```

Open:

- http://localhost:8001/health
- http://localhost:8001/docs

### 2) Start ngrok (for Twilio webhook)

In a separate terminal:

```powershell
ngrok http 8001
```

Copy the **HTTPS** forwarding URL from ngrok and set your Twilio WhatsApp webhook to:

```
https://<ngrok-id>.ngrok-free.app/webhook/whatsapp
```

## WhatsApp usage

- Send a report (PDF/image) via WhatsApp.
- Reply with a language keyword: `english` / `telugu` / `hindi` / `bengali`
- Reply with `pure` to get a pure-language explanation.
- If voice is enabled in your flow, reply with `voice` to get an audio version.

## Voice/TTS note (FFmpeg)

If you use voice replies and you see warnings about FFmpeg, install FFmpeg and ensure it is on PATH.

## Troubleshooting

### “Could not import module main”

You likely started uvicorn from the wrong folder. Use the command in **Run locally** above (it points `--app-dir` to `FastAPI/`).

### `ModuleNotFoundError: No module named 'pymupdf'`

Make sure you run uvicorn using the venv python (`.\med\Scripts\python.exe ...`) so it uses your installed packages.

### `.env` or `med/` still getting pushed

`.gitignore` only affects files that are **not already tracked**. If they were committed earlier, untrack them:

```bash
git rm -r --cached med
git rm --cached .env
```

## License

Add your license here.