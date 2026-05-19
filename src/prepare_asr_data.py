import os
import pandas as pd
from datasets import Dataset, DatasetDict, Audio

# =========================
# 1. Load cleaned CSV
# =========================
INPUT_CSV = "outputs/common_voice_cleaned.csv"
df = pd.read_csv(INPUT_CSV)

print("Loaded cleaned CSV")
print("Total rows:", len(df))
print(df.head())

# =========================
# 2. Clean split column
# =========================
df["split"] = df["split"].astype(str).str.strip().str.lower()

print("\nUnique split values:")
print(df["split"].value_counts(dropna=False))

# =========================
# 3. Keep only train/dev/test
# =========================
df = df[df["split"].isin(["train", "dev", "test"])].copy()

print("\nRows after keeping only train/dev/test:", len(df))
print(df["split"].value_counts())

# =========================
# 4. Create separate dataframes
# =========================
train_df = df[df["split"] == "train"].copy()
dev_df = df[df["split"] == "dev"].copy()
test_df = df[df["split"] == "test"].copy()

print("\nTrain samples:", len(train_df))
print("Dev samples:", len(dev_df))
print("Test samples:", len(test_df))

# =========================
# 5. Keep only required columns
# =========================
train_df = train_df[["audio_path", "transcript"]].copy()
dev_df = dev_df[["audio_path", "transcript"]].copy()
test_df = test_df[["audio_path", "transcript"]].copy()

train_df = train_df.rename(columns={"audio_path": "audio", "transcript": "text"})
dev_df = dev_df.rename(columns={"audio_path": "audio", "transcript": "text"})
test_df = test_df.rename(columns={"audio_path": "audio", "transcript": "text"})

# =========================
# 6. Convert to Hugging Face Dataset
# =========================
train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
dev_dataset = Dataset.from_pandas(dev_df, preserve_index=False)
test_dataset = Dataset.from_pandas(test_df, preserve_index=False)

dataset = DatasetDict({
    "train": train_dataset,
    "validation": dev_dataset,
    "test": test_dataset
})

print("\nDatasetDict created successfully:")
print(dataset)

# =========================
# 7. Cast audio column to 16 kHz
# =========================
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

print("\nAudio column casted to 16kHz successfully")
print(dataset)


# =========================
# 9. Save processed dataset
# =========================
SAVE_PATH = "outputs/asr_ready_dataset"
os.makedirs("outputs", exist_ok=True)
dataset.save_to_disk(SAVE_PATH)

print(f"\nSaved ASR-ready dataset to: {SAVE_PATH}")