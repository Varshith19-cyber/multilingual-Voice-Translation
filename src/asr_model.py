import os
import pandas as pd
import librosa

# =========================
# 1. Paths
# =========================
DATA_PATH = "data/common_voice/sps-corpus-3.0-2026-03-09-en"
TSV_FILE = os.path.join(DATA_PATH, "ss-corpus-en.tsv")
AUDIO_DIR = os.path.join(DATA_PATH, "audios")

# =========================
# 2. Load dataset
# =========================
df = pd.read_csv(TSV_FILE, sep="\t")

print("Original columns:")
print(df.columns.tolist())
print("\nOriginal total samples:", len(df))

# =========================
# 3. Pick useful columns only
# =========================
# We don't know the exact transcript column name for sure,
# so we check common possibilities safely.
possible_text_cols = ["sentence", "text", "transcript", "transcription", "normalized_text"]
text_col = None

for col in possible_text_cols:
    if col in df.columns:
        text_col = col
        break

if text_col is None:
    raise ValueError(
        f"Could not find transcript column. Available columns are: {df.columns.tolist()}"
    )

useful_cols = ["audio_file", text_col]

if "split" in df.columns:
    useful_cols.append("split")

# Keep only columns that exist
df = df[useful_cols].copy()

# Rename transcript column to a standard name
df = df.rename(columns={text_col: "transcript"})

print("\nColumns kept:")
print(df.columns.tolist())

# =========================
# 4. Create full audio paths
# =========================
df["audio_path"] = df["audio_file"].apply(lambda x: os.path.join(AUDIO_DIR, str(x)))

# =========================
# 5. Remove rows with missing transcript/audio path
# =========================
df = df.dropna(subset=["transcript", "audio_path"])
df["transcript"] = df["transcript"].astype(str).str.strip()

# Remove empty transcripts
df = df[df["transcript"] != ""]

# =========================
# 6. Remove missing audio files
# =========================
df["file_exists"] = df["audio_path"].apply(os.path.exists)

missing_count = (~df["file_exists"]).sum()
print("\nMissing audio files:", missing_count)

df = df[df["file_exists"]].copy()
df = df.drop(columns=["file_exists"])

print("Remaining samples after cleaning:", len(df))

# =========================
# 7. Print split counts
# =========================
if "split" in df.columns:
    print("\nSplit counts:")
    print(df["split"].value_counts(dropna=False))
else:
    print("\nNo split column found in dataset.")

# =========================
# 8. Show sample rows
# =========================
print("\nCleaned dataset preview:")
print(df.head())

# =========================
# 9. Load one audio sample with librosa
# =========================
sample_path = df.iloc[0]["audio_path"]
sample_text = df.iloc[0]["transcript"]

print("\nLoading one audio sample...")
print("Sample path:", sample_path)
print("Sample transcript:", sample_text)

# sr=None keeps original sample rate
audio, sr = librosa.load(sample_path, sr=None)

print("\nAudio loaded successfully!")
print("Sample rate:", sr)
print("Number of samples:", len(audio))
print("Duration (seconds):", round(len(audio) / sr, 2))
print("First 10 audio values:", audio[:10])

# =========================
# 10. Optional: save cleaned CSV
# =========================
OUTPUT_CSV = "outputs/common_voice_cleaned.csv"
os.makedirs("outputs", exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\nCleaned CSV saved to: {OUTPUT_CSV}")