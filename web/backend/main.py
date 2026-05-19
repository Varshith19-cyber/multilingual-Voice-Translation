from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os
import re
import librosa
import torch
from gtts import gTTS
import whisper
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import shutil
import uuid
import numpy as np
import soundfile as sf

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
WHISPER_MODEL_NAME = "small"
TRANSLATION_MODEL_NAME = "facebook/nllb-200-distilled-600M"
UPLOAD_DIR = "temp_uploads"
OUTPUT_DIR = "outputs"

# Language Mapping (NLLB language codes)
LANG_MAP = {
    "English": "eng_Latn", "Hindi": "hin_Deva", "Telugu": "tel_Telu", "Tamil": "tam_Taml",
    "Kannada": "kan_Knda", "Malayalam": "mal_Mlym", "Bengali": "ben_Beng", "Marathi": "mar_Deva",
    "Gujarati": "guj_Gujr", "Punjabi": "pan_Guru", "French": "fra_Latn", "Spanish": "spa_Latn",
    "German": "deu_Latn", "Chinese": "zho_Hans", "Japanese": "jpn_Jpan", "Russian": "rus_Cyrl",
    "Arabic": "arb_Arab", "Portuguese": "por_Latn", "Italian": "ita_Latn"
}

# Reverse mapping to get display name from Whisper code
WHISPER_TO_NAME = {
    "en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada",
    "ml": "Malayalam", "bn": "Bengali", "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi",
    "fr": "French", "es": "Spanish", "de": "German", "zh": "Chinese", "ja": "Japanese",
    "ru": "Russian", "ar": "Arabic", "pt": "Portuguese", "it": "Italian"
}

WHISPER_MAP = {v: k for k, v in WHISPER_TO_NAME.items()}

# gTTS language codes
GTTS_MAP = {
    "English": "en", "Hindi": "hi", "Telugu": "te", "Tamil": "ta", "Kannada": "kn",
    "Malayalam": "ml", "Bengali": "bn", "Marathi": "mr", "Gujarati": "gu", "Punjabi": "pa",
    "French": "fr", "Spanish": "es", "German": "de", "Chinese": "zh-CN", "Japanese": "ja",
    "Russian": "ru", "Arabic": "ar", "Portuguese": "pt", "Italian": "it"
}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

models = {}

@app.on_event("startup")
def load_models():
    print("🚀 Loading AI Models...")
    models["asr_model"] = whisper.load_model(WHISPER_MODEL_NAME)
    models["translation_tokenizer"] = AutoTokenizer.from_pretrained(TRANSLATION_MODEL_NAME)
    models["translation_model"] = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL_NAME)
    print("✅ Models loaded successfully!")

def clean_asr_text(text: str) -> str:
    text = text.strip()
    return re.sub(r"\s+", " ", text).strip() if text else ""

async def perform_translation(text: str, source_lang: str, target_lang: str):
    src_code = LANG_MAP.get(source_lang, "eng_Latn")
    tgt_code = LANG_MAP.get(target_lang, "hin_Deva")
    
    print(f"🔄 Translating from {source_lang} ({src_code}) to {target_lang} ({tgt_code})...")
    
    # Force tokenizer to the correct source language
    models["translation_tokenizer"].src_lang = src_code
    
    inputs = models["translation_tokenizer"](text, return_tensors="pt")
    
    # Get the target language token ID safely
    try:
        tgt_lang_id = models["translation_tokenizer"].lang_code_to_id[tgt_code]
    except AttributeError:
        tgt_lang_id = models["translation_tokenizer"].convert_tokens_to_ids(tgt_code)
    
    # Optimization: Use higher beam search for international/complex languages to ensure perfection
    complex_langs = ["Japanese", "Chinese", "Arabic", "Russian", "Korean"]
    if any(lang in source_lang or lang in target_lang for lang in complex_langs):
        beams = 5 # Maximum thinking power for complex scripts
    else:
        beams = 3 # Standard high-quality thinking power
    
    with torch.no_grad():
        translated_tokens = models["translation_model"].generate(
            **inputs, 
            forced_bos_token_id=tgt_lang_id, 
            max_length=256, 
            num_beams=beams, 
            no_repeat_ngram_size=3,
            do_sample=False,
            early_stopping=True
        )
    
    translation = models["translation_tokenizer"].batch_decode(translated_tokens, skip_special_tokens=True)[0]
    return translation

@app.post("/translate-voice")
async def translate_voice(file: UploadFile = File(...), source_lang: str = Form("Auto-Detect"), target_lang: str = Form("Hindi")):
    file_id = str(uuid.uuid4())
    input_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
    with open(input_path, "wb") as b: shutil.copyfileobj(file.file, b)
    
    try:
        audio, sr = librosa.load(input_path, sr=16000)
        
        # 1. Advanced VAD (Voice Activity Detection) Filter
        # Filters out repetitive hiss/noise that causes "Aap aur aap" loops
        energy = np.sqrt(np.mean(audio**2))
        if energy < 0.01: # Threshold for silence/background hiss
            raise HTTPException(status_code=400, detail="Audio too quiet or only contains noise. Please speak louder.")

        audio, _ = librosa.effects.trim(audio, top_db=25)
        audio = librosa.util.normalize(audio)
        
        # Whisper ASR - Aggressive Hallucination Suppression
        w_lang = None if source_lang == "Auto-Detect" else WHISPER_MAP.get(source_lang)
        print(f"🎙️ Transcribing (Safe Mode)...")
        
        with torch.no_grad():
            res = models["asr_model"].transcribe(
                audio, 
                fp16=False, 
                language=w_lang, 
                temperature=0, 
                beam_size=1,
                # Aggressive guards
                logprob_threshold=-0.8,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.0,
                initial_prompt="VocalBridge AI Transcription."
            )
        
        source_text = clean_asr_text(res["text"])
        if len(source_text) < 2: raise HTTPException(status_code=400, detail="Speech not clear enough.")

        # Calculate Confidence Score
        avg_logprob = res.get("segments", [{}])[0].get("avg_logprob", -0.5)
        accuracy_percent = min(100, max(0, int(100 * (np.exp(avg_logprob)))))
        
        detected_lang_code = res.get("language", "en")
        actual_source_lang = WHISPER_TO_NAME.get(detected_lang_code, "English") if source_lang == "Auto-Detect" else source_lang

        translated_text = await perform_translation(source_text, actual_source_lang, target_lang)
        
        # Save audio files
        in_fn, out_fn = f"{file_id}_input.mp3", f"{file_id}_output.mp3"
        sf.write(os.path.join(OUTPUT_DIR, in_fn), audio, 16000)
        
        t_code = GTTS_MAP.get(target_lang, "hi")
        try:
            gTTS(text=translated_text, lang=t_code).save(os.path.join(OUTPUT_DIR, out_fn))
        except:
            gTTS(text="Voice not supported", lang="en").save(os.path.join(OUTPUT_DIR, out_fn))
            
        # Terminal Accuracy Report
        print("\n" + "="*40)
        print("📊 AI ACCURACY REPORT")
        print("="*40)
        print(f"🌍 Detected Language : {actual_source_lang}")
        print(f"📝 Transcription     : \"{source_text}\"")
        print(f"🎯 Confidence Score   : {accuracy_percent}%")
        print(f"✨ Translation Result : \"{translated_text}\"")
        print("="*40 + "\n")

        return {
            "source_text": source_text, 
            "translated_text": translated_text, 
            "audio_url": f"/audio/{out_fn}", 
            "source_audio_url": f"/audio/{in_fn}",
            "detected_source_lang": actual_source_lang,
            "accuracy": accuracy_percent
        }
    except Exception as e:
        print(f"❌ Error: {e}"); raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(input_path): os.remove(input_path)

@app.post("/translate-text")
async def translate_text(text: str = Form(...), source_lang: str = Form("English"), target_lang: str = Form("Hindi")):
    try:
        translated_text = await perform_translation(text, source_lang, target_lang)
        file_id = str(uuid.uuid4())
        in_fn, out_fn = f"{file_id}_source.mp3", f"{file_id}_output.mp3"
        
        s_code = GTTS_MAP.get(source_lang, "en")
        t_code = GTTS_MAP.get(target_lang, "hi")
        
        try: gTTS(text=text, lang=s_code).save(os.path.join(OUTPUT_DIR, in_fn))
        except: gTTS(text="N/A", lang="en").save(os.path.join(OUTPUT_DIR, in_fn))
            
        try: gTTS(text=translated_text, lang=t_code).save(os.path.join(OUTPUT_DIR, out_fn))
        except: gTTS(text="N/A", lang="en").save(os.path.join(OUTPUT_DIR, out_fn))

        return {"source_text": text, "translated_text": translated_text, "audio_url": f"/audio/{out_fn}", "source_audio_url": f"/audio/{in_fn}"}
    except Exception as e:
        print(f"❌ Error: {e}"); raise HTTPException(status_code=500, detail=str(e))

@app.get("/audio/{filename}")
async def get_audio(filename: str):
    p = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(p): return FileResponse(p)
    raise HTTPException(status_code=404)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
