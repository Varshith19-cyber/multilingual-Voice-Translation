import re
import librosa
import torch
from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2ForCTC,
    MarianMTModel,
    MarianTokenizer
)

# =========================
# 1. Paths / models
# =========================
AUDIO_PATH = "data/common_voice/sps-corpus-3.0-2026-03-09-en/audios/spontaneous-speech-en-1.mp3"

ASR_MODEL_NAME = "facebook/wav2vec2-base-960h"
TRANSLATION_MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"

# =========================
# 2. Improved text cleaner
# =========================
def clean_asr_text(text: str) -> str:
    text = text.lower().strip()

    # remove filler words
    text = re.sub(r"\b(ah|uh|um)\b", "", text)

    # fix common ASR mistakes
    text = re.sub(r"\brunning a stretching\b", "running and stretching", text)

    # normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    # capitalize first letter
    if text:
        text = text[0].upper() + text[1:]

    # add punctuation
    if text and text[-1] not in ".!?":
        text += "."

    return text

# =========================
# 3. Load ASR model
# =========================
print("Loading ASR model...")
asr_processor = Wav2Vec2Processor.from_pretrained(ASR_MODEL_NAME)
asr_model = Wav2Vec2ForCTC.from_pretrained(ASR_MODEL_NAME)

# =========================
# 4. Load translation model
# =========================
print("Loading translation model...")
translation_tokenizer = MarianTokenizer.from_pretrained(TRANSLATION_MODEL_NAME)
translation_model = MarianMTModel.from_pretrained(TRANSLATION_MODEL_NAME)

print("Models loaded successfully!")

# =========================
# 5. Load audio
# =========================
audio, sr = librosa.load(AUDIO_PATH, sr=16000)

print("\nAudio loaded")
print("Sample rate:", sr)
print("Audio length:", len(audio))

# =========================
# 6. Speech to text (ASR)
# =========================
asr_inputs = asr_processor(
    audio,
    sampling_rate=16000,
    return_tensors="pt",
    padding=True
)

with torch.no_grad():
    logits = asr_model(asr_inputs.input_values).logits

predicted_ids = torch.argmax(logits, dim=-1)
raw_english_text = asr_processor.batch_decode(predicted_ids)[0]

# Clean text
cleaned_english_text = clean_asr_text(raw_english_text)

print("\nRaw English transcription:")
print(raw_english_text)

print("\nCleaned English transcription:")
print(cleaned_english_text)

# =========================
# 7. Translation
# =========================
translation_inputs = translation_tokenizer(
    [cleaned_english_text],
    return_tensors="pt",
    padding=True,
    truncation=True
)

with torch.no_grad():
    translated = translation_model.generate(**translation_inputs)

hindi_text = translation_tokenizer.decode(translated[0], skip_special_tokens=True)

print("\nHindi translation:")
print(hindi_text)