from transformers import MarianMTModel, MarianTokenizer

MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"

# Example text from your ASR / dataset style
TEXT = "I work out a lot, running, stretching, and taking care of myself through a healthy diet."

print("Loading translation model...")
tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
model = MarianMTModel.from_pretrained(MODEL_NAME)

print("Model loaded successfully!")

# Tokenize input
inputs = tokenizer([TEXT], return_tensors="pt", padding=True)

# Generate translation
translated = model.generate(**inputs)

# Decode output
output_text = tokenizer.decode(translated[0], skip_special_tokens=True)

print("\nEnglish input:")
print(TEXT)

print("\nHindi translation:")
print(output_text)