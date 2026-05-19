import os
import re
import json
import numpy as np
import pandas as pd
import librosa
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import evaluate
from datasets import Dataset, DatasetDict
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
    Wav2Vec2ForCTC,
    TrainingArguments,
    Trainer
)

# =========================
# 1. Paths and model
# =========================
INPUT_CSV = "outputs/common_voice_cleaned.csv"
OUTPUT_DIR = "models/asr_wav2vec2_finetuned"
MODEL_NAME = "facebook/wav2vec2-base-960h"
TARGET_SR = 16000

# =========================
# 2. Load cleaned CSV
# =========================
df = pd.read_csv(INPUT_CSV)

print("Loaded cleaned CSV:", len(df))

# Keep only proper splits
df["split"] = df["split"].astype(str).str.strip().str.lower()
df = df[df["split"].isin(["train", "dev", "test"])].copy()

print("\nSplit counts:")
print(df["split"].value_counts())

# Keep only required columns
df = df[["audio_path", "transcript", "split"]].copy()

# =========================
# 3. Clean transcript text
# =========================
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)   # remove tags like <disfluency>
    text = re.sub(r"[^a-z' ]", " ", text)  # keep only letters, apostrophe, space
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["text"] = df["transcript"].apply(clean_text)
df = df[df["text"].str.len() > 0].copy()

print("\nRows after text cleaning:", len(df))

# =========================
# 4. Build train / validation sets
# =========================
train_df = df[df["split"] == "train"][["audio_path", "text"]].copy()
val_df = df[df["split"] == "dev"][["audio_path", "text"]].copy()

# Small subset for first run
train_df = train_df.head(200).copy()
val_df = val_df.head(50).copy()

print("\nUsing subset for first run:")
print("Train:", len(train_df))
print("Validation:", len(val_df))

# Rename audio_path -> audio
train_df = train_df.rename(columns={"audio_path": "audio"})
val_df = val_df.rename(columns={"audio_path": "audio"})

# Convert to HF datasets
dataset = DatasetDict({
    "train": Dataset.from_pandas(train_df, preserve_index=False),
    "validation": Dataset.from_pandas(val_df, preserve_index=False)
})

print("\nDataset created:")
print(dataset)

print("\nSample cleaned text:")
print(dataset["train"][0]["text"])

# =========================
# 5. Build vocabulary
# =========================
def extract_all_chars(batch):
    all_text = " ".join(batch["text"])
    vocab = list(set(all_text))
    return {"vocab": [vocab]}

train_vocab = dataset["train"].map(
    extract_all_chars,
    batched=True,
    batch_size=-1,
    keep_in_memory=True,
    remove_columns=dataset["train"].column_names
)

val_vocab = dataset["validation"].map(
    extract_all_chars,
    batched=True,
    batch_size=-1,
    keep_in_memory=True,
    remove_columns=dataset["validation"].column_names
)

vocab_list = list(set(train_vocab["vocab"][0]) | set(val_vocab["vocab"][0]))
vocab_list = sorted(vocab_list)

vocab_dict = {v: k for k, v in enumerate(vocab_list)}

if " " in vocab_dict:
    vocab_dict["|"] = vocab_dict[" "]
    del vocab_dict[" "]

vocab_dict["[UNK]"] = len(vocab_dict)
vocab_dict["[PAD]"] = len(vocab_dict)

os.makedirs(OUTPUT_DIR, exist_ok=True)
vocab_path = os.path.join(OUTPUT_DIR, "vocab.json")

with open(vocab_path, "w", encoding="utf-8") as f:
    json.dump(vocab_dict, f, indent=2)

print("\nVocabulary saved at:", vocab_path)
print("Vocabulary size:", len(vocab_dict))

# =========================
# 6. Tokenizer + processor
# =========================
tokenizer = Wav2Vec2CTCTokenizer(
    vocab_file=vocab_path,
    unk_token="[UNK]",
    pad_token="[PAD]",
    word_delimiter_token="|"
)

feature_extractor = Wav2Vec2FeatureExtractor(
    feature_size=1,
    sampling_rate=TARGET_SR,
    padding_value=0.0,
    do_normalize=True,
    return_attention_mask=True
)

processor = Wav2Vec2Processor(
    feature_extractor=feature_extractor,
    tokenizer=tokenizer
)

# =========================
# 7. Prepare dataset
# =========================
def prepare_dataset(batch):
    audio_path = batch["audio"]

    # Load audio with librosa directly from file path
    audio_array, sr = librosa.load(audio_path, sr=TARGET_SR)

    batch["input_values"] = processor(
        audio_array,
        sampling_rate=TARGET_SR
    ).input_values[0]

    batch["labels"] = processor.tokenizer(batch["text"]).input_ids

    return batch

dataset = dataset.map(
    prepare_dataset,
    remove_columns=dataset["train"].column_names
)

print("\nDataset prepared for training")
print(dataset)

# =========================
# 8. Data collator
# =========================
@dataclass
class DataCollatorCTCWithPadding:
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, features: List[Dict[str, Union[List[int], np.ndarray]]]) -> Dict[str, Any]:
        input_features = [{"input_values": feature["input_values"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt"
        )

        labels_batch = self.processor.tokenizer.pad(
    label_features,
    padding=self.padding,
    return_tensors="pt"
)

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        batch["labels"] = labels
        return batch

data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True)

# =========================
# 9. WER metric
# =========================
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_logits = pred.predictions
    pred_ids = np.argmax(pred_logits, axis=-1)

    pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(pred.label_ids, group_tokens=False)

    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

# =========================
# 10. Load pretrained model
# =========================
model = Wav2Vec2ForCTC.from_pretrained(
    MODEL_NAME,
    vocab_size=len(processor.tokenizer),
    pad_token_id=processor.tokenizer.pad_token_id,
    ctc_loss_reduction="mean"
)

model.freeze_feature_encoder()

# =========================
# 11. Training arguments
# =========================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=10,
    num_train_epochs=1,
    learning_rate=1e-4,
    warmup_steps=20,
    save_total_limit=2,
    fp16=False,
    report_to="none"
)

# =========================
# 12. Trainer
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=processor,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# =========================
# 13. Start training
# =========================
trainer.train()

# =========================
# 14. Save model and processor
# =========================
trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

print("\nTraining completed successfully")
print("Saved model to:", OUTPUT_DIR)