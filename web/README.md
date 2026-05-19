# VocalBridge AI - Voice Translation System

A clean, modern, and interactive web interface for English to Hindi voice translation. Built for SEPM (Software Engineering and Project Management) project.

## Features
- **Instant Recording**: Record voice directly from the browser.
- **Audio Upload**: Support for uploading audio files.
- **AI-Powered ASR**: Uses Facebook's `wav2vec2` for accurate speech recognition.
- **Neural Translation**: Uses `MarianMT` for high-quality English to Hindi translation.
- **Text-to-Speech**: Listen to the translated output in Hindi.
- **Premium UI**: Glassmorphism design with smooth animations.

## Tech Stack
- **Frontend**: Vite, React, Framer Motion, Lucide Icons.
- **Backend**: FastAPI, Uvicorn.
- **AI Models**: Transformers (Hugging Face), Librosa, gTTS.

## How to Run

### 1. Start the Backend
```bash
cd web/backend
pip install -r requirements.txt
python main.py
```

### 2. Start the Frontend
```bash
cd web/frontend
npm install
npm run dev
```

The frontend will be available at `http://localhost:5173`.
The backend will be running at `http://localhost:8000`.
