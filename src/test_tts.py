from gtts import gTTS
import os

# Hindi text (you can change this)
text = "मैं बहुत मेहनत करता हूँ और एक स्वस्थ आहार के ज़रिए अपनी देखभाल करता हूँ।"

# Output file
output_file = "outputs/hindi_output.mp3"

# Create TTS
tts = gTTS(text=text, lang='hi')

# Save file
os.makedirs("outputs", exist_ok=True)
tts.save(output_file)

print("✅ Audio saved at:", output_file)
