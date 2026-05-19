import librosa
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

MODEL_NAME = "facebook/wav2vec2-base-960h"
AUDIO_PATH = "data/common_voice/sps-corpus-3.0-2026-03-09-en/audios/spontaneous-speech-en-1.mp3"

# Load original pretrained model and processor
processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)

# Load audio
audio, sr = librosa.load(AUDIO_PATH, sr=16000)

print("Loaded audio sample")
print("Sample rate:", sr)
print("Audio length:", len(audio))

# Prepare input
inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)

# Predict
with torch.no_grad():
    logits = model(inputs.input_values).logits

predicted_ids = torch.argmax(logits, dim=-1)

# Decode
transcription = processor.batch_decode(predicted_ids)[0]

print("\n🎤 Pretrained model transcription:")
print(transcription)