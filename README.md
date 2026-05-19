# Multilingual Voice Translation

VocalBridge is a full-stack multilingual speech and text translation system. It records or accepts speech from the browser, transcribes it with Whisper, translates it with Meta NLLB-200, and generates playable translated audio using text-to-speech.

The project is built as a Software Engineering and Project Management submission with a modern React frontend, FastAPI backend, machine learning inference pipeline, dataset preparation scripts, training utilities, and evaluation reports.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Supported Languages](#supported-languages)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Evaluation and Benchmarks](#evaluation-and-benchmarks)
- [GitHub Notes](#github-notes)
- [Future Scope](#future-scope)

## Overview

VocalBridge focuses on real-time multilingual communication. Users can speak or type in one language, select a target language, and receive translated text with generated audio playback.

The application supports two main workflows:

- Voice translation: browser microphone input is sent to the backend for transcription, translation, and audio generation.
- Text translation: typed text is translated directly and converted to speech.

The system also includes session history, confidence scoring, original audio playback, translated audio playback, copy/download controls, playback speed control, and light/dark theme support.

## Key Features

- Browser-based voice recording with live microphone interaction.
- Text-to-text translation mode for typed input.
- Auto-detection support for spoken source language.
- Multilingual translation across Indian and international languages.
- Original transcription and translated output display.
- Playable source audio and translated audio.
- Download buttons for generated audio files.
- Translation history stored in local browser storage.
- Session confidence score display.
- Playback speed controls from 0.5x to 2.5x.
- Responsive React interface with modern animations.
- FastAPI backend for ML inference and audio serving.
- Dataset preparation, ASR training, and evaluation scripts.

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, Vite, Framer Motion, Lucide React, Axios |
| Backend | FastAPI, Uvicorn, Python Multipart |
| Speech Recognition | OpenAI Whisper |
| Translation | Meta NLLB-200 Distilled 600M |
| Text to Speech | gTTS |
| Audio Processing | Librosa, SoundFile, NumPy |
| ML Framework | PyTorch, Hugging Face Transformers |
| Training Utilities | Datasets, Evaluate, Wav2Vec2 CTC |

## Architecture

```mermaid
flowchart LR
    User["User"] --> Frontend["React + Vite Frontend"]
    Frontend --> API["FastAPI Backend"]
    API --> ASR["Whisper ASR"]
    ASR --> Translation["NLLB-200 Translation"]
    Translation --> TTS["gTTS Audio Generation"]
    TTS --> API
    API --> Frontend
    Frontend --> Result["Text, Audio Playback, History"]
```

### Voice Translation Flow

1. User records audio in the browser.
2. Frontend sends the audio file to `/translate-voice`.
3. Backend performs audio loading, trimming, normalization, and quiet-audio filtering.
4. Whisper transcribes the speech and detects the language when auto-detect is selected.
5. NLLB-200 translates the text into the selected target language.
6. gTTS generates the translated audio file.
7. Frontend displays the source text, translated text, confidence score, and playback controls.

### Text Translation Flow

1. User enters text in the frontend.
2. Frontend sends the form data to `/translate-text`.
3. Backend translates the text with NLLB-200.
4. gTTS generates source and translated audio.
5. Frontend displays translated text and audio controls.

## Supported Languages

The web app currently exposes these languages:

- Auto-Detect
- English
- Hindi
- Telugu
- Tamil
- Kannada
- Malayalam
- Bengali
- Marathi
- Gujarati
- Punjabi
- French
- Spanish
- German
- Chinese
- Japanese
- Russian
- Arabic
- Portuguese
- Italian

## Project Structure

```text
voice_project/
├── README.md
├── PROJECT_SUMMARY.txt
├── .gitignore
├── download_samanantar.py
├── src/
│   ├── asr_model.py
│   ├── asr_translate_pipeline.py
│   ├── check_translation_data.py
│   ├── full_voice_translation_pipeline.py
│   ├── prepare_asr_data.py
│   ├── record_and_translate.py
│   ├── test_asr.py
│   ├── test_translation.py
│   ├── test_tts.py
│   └── train_asr.py
└── web/
    ├── README.md
    ├── backend/
    │   ├── main.py
    │   ├── requirements.txt
    │   ├── check_benchmarks.py
    │   ├── validation_report.py
    │   ├── calculate_actual_accuracy.py
    │   ├── final_project_score.py
    │   ├── ml_evaluation_pipeline.py
    │   └── professional_dataset_accuracy.py
    └── frontend/
        ├── package.json
        ├── vite.config.js
        ├── index.html
        └── src/
            ├── App.jsx
            ├── App.css
            ├── index.css
            └── main.jsx
```

## Installation

### Prerequisites

Install these before running the project:

- Python 3.10 or newer
- Node.js 18 or newer
- npm
- Git
- FFmpeg, required by Whisper/audio processing

### Clone the Repository

```bash
git clone https://github.com/your-username/multilingual-voice-translation.git
cd multilingual-voice-translation
```

If you are already inside this local project folder, skip cloning.

### Backend Setup

From the project root:

```bash
cd web/backend
python -m venv .venv
```

Activate the virtual environment.

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install backend dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Frontend Setup

Open a second terminal from the project root:

```bash
cd web/frontend
npm install
```

## Running the Application

### Start the Backend

From `web/backend`:

```bash
python main.py
```

The backend starts at:

```text
http://localhost:8000
```

The first backend run can take time because Whisper and NLLB model files may need to download.

### Start the Frontend

From `web/frontend`:

```bash
npm run dev
```

The frontend starts at:

```text
http://localhost:5173
```

Open the frontend URL in your browser and allow microphone access when using voice mode.

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/translate-voice` | Accepts an uploaded audio file and returns source text, translated text, detected language, confidence score, and audio URLs. |
| `POST` | `/translate-text` | Accepts typed text and returns translated text plus source/translated audio URLs. |
| `GET` | `/audio/{filename}` | Serves generated source or translated audio files. |

### `/translate-voice` Form Fields

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `file` | File | Yes | Audio file recorded or uploaded from the frontend. |
| `source_lang` | String | No | Source language, defaults to `Auto-Detect`. |
| `target_lang` | String | No | Target language, defaults to `Hindi`. |

### `/translate-text` Form Fields

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `text` | String | Yes | Text to translate. |
| `source_lang` | String | No | Source language, defaults to `English`. |
| `target_lang` | String | No | Target language, defaults to `Hindi`. |

## Machine Learning Pipeline

The repository contains both application inference code and supporting ML scripts.

### Inference Models

- Whisper Small is used for automatic speech recognition.
- NLLB-200 Distilled 600M is used for multilingual translation.
- gTTS is used for generated speech playback.

### Training and Data Scripts

| Script | Purpose |
| --- | --- |
| `src/prepare_asr_data.py` | Converts cleaned Common Voice data into an ASR-ready Hugging Face dataset. |
| `src/train_asr.py` | Fine-tunes a Wav2Vec2 CTC model on prepared speech data. |
| `src/asr_translate_pipeline.py` | Runs a speech recognition plus translation pipeline. |
| `src/full_voice_translation_pipeline.py` | Runs a full speech-to-text-to-translation-to-speech workflow. |
| `src/record_and_translate.py` | Provides a local recording and translation workflow. |
| `download_samanantar.py` | Downloads a Samanantar dataset subset for translation experiments. |

Generated datasets, model checkpoints, and audio outputs are intentionally excluded from Git because they can be large.

## Evaluation and Benchmarks

The backend includes helper scripts for project validation and reporting:

| Script | Purpose |
| --- | --- |
| `web/backend/check_benchmarks.py` | Prints model benchmark notes for Whisper and NLLB-200. |
| `web/backend/validation_report.py` | Generates a validation-style report for project submission. |
| `web/backend/calculate_actual_accuracy.py` | Evaluates translation behavior on sample test cases. |
| `web/backend/ml_evaluation_pipeline.py` | Runs an ML evaluation workflow for translation quality. |
| `web/backend/professional_dataset_accuracy.py` | Evaluates translation performance using dataset examples. |
| `web/backend/final_project_score.py` | Produces a final project scoring summary. |

Example:

```bash
cd web/backend
python validation_report.py
python check_benchmarks.py
```

## GitHub Notes

The following folders are ignored and should not be pushed directly to GitHub:

- `data/`
- `models/`
- `outputs/`
- `samanantar_subset/`
- `web/frontend/node_modules/`
- `web/backend/outputs/`
- `web/backend/temp_uploads/`

This keeps the repository lightweight and avoids uploading generated datasets, trained model checkpoints, temporary audio files, and installed dependencies.

To push this project after creating an empty GitHub repository:

```bash
git remote add origin https://github.com/your-username/multilingual-voice-translation.git
git push -u origin main
```

If a remote already exists:

```bash
git remote set-url origin https://github.com/your-username/multilingual-voice-translation.git
git push -u origin main
```

## Future Scope

- Add offline text-to-speech support.
- Add Docker setup for one-command local deployment.
- Store translation history in a database for authenticated users.
- Add model quantization for faster CPU inference.
- Add automated tests for backend endpoints and frontend workflows.
- Add deployment configuration for cloud hosting.

## Author

Developed by Varshith Rao as a multilingual AI voice translation project.
