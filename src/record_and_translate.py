import os
import re
import time
import torch
import librosa
import sounddevice as sd
from scipy.io.wavfile import write
from gtts import gTTS
from playsound import playsound
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

# =========================
# 1. Settings
# =========================
SAMPLE_RATE = 16000
DURATION = 8
RECORDED_AUDIO_PATH = "outputs/user_recording.wav"
OUTPUT_AUDIO_PATH = "outputs/translated_output.mp3"

WHISPER_MODEL_NAME = "openai/whisper-medium"
TRANSLATION_MODEL_NAME = "facebook/nllb-200-distilled-600M"

# =========================
# 2. Language maps
# =========================
WHISPER_LANG_MAP = {
    "en": "english",
    "hi": "hindi",
    "te": "telugu",
    "es": "spanish",
    "fr": "french",
    "de": "german",
    "ar": "arabic",
}

NLLB_LANG_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "te": "tel_Telu",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "ar": "arb_Arab",
}

GTTS_LANG_MAP = {
    "en": "en",
    "hi": "hi",
    "te": "te",
    "es": "es",
    "fr": "fr",
    "de": "de",
    "ar": "ar",
}

LANG_NAME_MAP = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ar": "Arabic",
}

# =========================
# 3. Text cleaning
# =========================
def clean_asr_text(text: str, lang_code: str) -> str:
    text = text.strip()

    if lang_code == "en":
        text = text.lower()
        text = re.sub(r"\b(ah|uh|um)\b", "", text)
        text = re.sub(r"\s+", " ", text).strip()

        if text:
            text = text[0].upper() + text[1:]

        if text and text[-1] not in ".!?":
            text += "."
    else:
        text = re.sub(r"\s+", " ", text).strip()

    return text

# =========================
# 4. Record audio
# =========================
def record_audio(filename: str, duration: int, sample_rate: int) -> None:
    print("\nRecording will start in 2 seconds...")
    time.sleep(2)
    print("Speak now...")

    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16"
    )
    sd.wait()

    write(filename, sample_rate, audio)
    print("Recording finished.")
    print("Saved recording to:", filename)

# =========================
# 5. Translate text using NLLB
# =========================
def translate_text(
    text: str,
    src_lang_code: str,
    tgt_lang_code: str,
    tokenizer,
    model
) -> str:
    if src_lang_code == tgt_lang_code:
        return text

    src_lang = NLLB_LANG_MAP[src_lang_code]
    tgt_lang = NLLB_LANG_MAP[tgt_lang_code]

    tokenizer.src_lang = src_lang
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_lang),
            max_length=256
        )

    translated_text = tokenizer.batch_decode(
        translated_tokens,
        skip_special_tokens=True
    )[0]

    return translated_text

# =========================
# 6. Automatic audio playback
# =========================
def play_translated_audio(audio_path: str) -> None:
    print("\nPlaying translated voice...")
    playsound(audio_path)
    print("Playback finished.")

# =========================
# 7. User selections
# =========================
def get_language_choice(prompt_text: str) -> str:
    print(prompt_text)
    print("en = English")
    print("hi = Hindi")
    print("te = Telugu")
    print("es = Spanish")
    print("fr = French")
    print("de = German")
    print("ar = Arabic")

    code = input("Enter language code: ").strip().lower()
    return code

def get_input_mode() -> str:
    print("\nChoose input mode:")
    print("1 = Speech input")
    print("2 = Text input")
    return input("Enter choice: ").strip()

def get_output_mode() -> str:
    print("\nChoose output mode:")
    print("1 = Text output only")
    print("2 = Audio output only")
    print("3 = Both text and audio")
    return input("Enter choice: ").strip()

# =========================
# 8. Main pipeline
# =========================
def main():
    os.makedirs("outputs", exist_ok=True)

    # Modes
    input_mode = get_input_mode()
    output_mode = get_output_mode()

    if input_mode not in {"1", "2"}:
        print("\nInvalid input mode.")
        return

    if output_mode not in {"1", "2", "3"}:
        print("\nInvalid output mode.")
        return

    # Languages
    src_lang_code = get_language_choice("\nChoose source language:")
    tgt_lang_code = get_language_choice("\nChoose target language:")

    if src_lang_code not in LANG_NAME_MAP or tgt_lang_code not in LANG_NAME_MAP:
        print("\nInvalid language code. Use only: en, hi, te, es, fr, de, ar")
        return

    print(f"\nSource language: {LANG_NAME_MAP[src_lang_code]}")
    print(f"Target language: {LANG_NAME_MAP[tgt_lang_code]}")

    # Load translation model first
    print("\nLoading translation model...")
    translation_tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL_NAME)
    translation_model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL_NAME)

    input_text = ""

    # -------------------------
    # Speech input
    # -------------------------
    if input_mode == "1":
        record_audio(RECORDED_AUDIO_PATH, DURATION, SAMPLE_RATE)

        audio, sr = librosa.load(RECORDED_AUDIO_PATH, sr=16000)
        print("\nRecorded audio loaded")
        print("Sample rate:", sr)
        print("Audio length:", len(audio))

        print("\nLoading Whisper ASR model...")
        device = 0 if torch.cuda.is_available() else -1

        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=WHISPER_MODEL_NAME,
            device=device
        )

        print("Models loaded successfully!")

        asr_result = asr_pipe(
            {"array": audio, "sampling_rate": 16000},
            generate_kwargs={
                "language": WHISPER_LANG_MAP[src_lang_code],
                "task": "transcribe"
            }
        )

        raw_text = asr_result["text"]
        cleaned_text = clean_asr_text(raw_text, src_lang_code)

        print(f"\nRaw {LANG_NAME_MAP[src_lang_code]} transcription:")
        print(raw_text)

        print(f"\nCleaned {LANG_NAME_MAP[src_lang_code]} transcription:")
        print(cleaned_text)

        input_text = cleaned_text

    # -------------------------
    # Text input
    # -------------------------
    elif input_mode == "2":
        print("\nEnter your text:")
        raw_text = input("Text: ").strip()
        cleaned_text = clean_asr_text(raw_text, src_lang_code)

        print(f"\nInput text ({LANG_NAME_MAP[src_lang_code]}):")
        print(raw_text)

        print(f"\nCleaned input text ({LANG_NAME_MAP[src_lang_code]}):")
        print(cleaned_text)

        input_text = cleaned_text

    # -------------------------
    # Translation
    # -------------------------
    translated_text = translate_text(
        input_text,
        src_lang_code,
        tgt_lang_code,
        translation_tokenizer,
        translation_model
    )

    # -------------------------
    # Output: text
    # -------------------------
    if output_mode in {"1", "3"}:
        print(f"\nTranslated text ({LANG_NAME_MAP[tgt_lang_code]}):")
        print(translated_text)

    # -------------------------
    # Output: audio
    # -------------------------
    if output_mode in {"2", "3"}:
        tts_lang = GTTS_LANG_MAP[tgt_lang_code]
        tts = gTTS(text=translated_text, lang=tts_lang)
        tts.save(OUTPUT_AUDIO_PATH)

        print("\nTranslated audio saved at:")
        print(OUTPUT_AUDIO_PATH)

        play_translated_audio(OUTPUT_AUDIO_PATH)

if __name__ == "__main__":
    main()