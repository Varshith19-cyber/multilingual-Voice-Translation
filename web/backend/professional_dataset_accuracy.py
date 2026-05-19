import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from datasets import load_from_disk
import time
from difflib import SequenceMatcher
import os

# Metric Function
def calculate_accuracy(reference, hypothesis):
    return SequenceMatcher(None, reference, hypothesis).ratio() * 100

def run_actual_dataset_test():
    print("="*75)
    print("📋 PROFESSIONAL DATASET ACCURACY REPORT (Samanantar English-Hindi)")
    print("="*75)

    dataset_path = "samanantar_subset"
    if not os.path.exists(dataset_path):
        print(f"❌ Error: Dataset folder '{dataset_path}' not found.")
        print("Please run 'python download_samanantar.py' first.")
        return

    print("\n[1] Loading AI Engine & Dataset...")
    tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")
    
    # Load the subset you downloaded
    dataset = load_from_disk(dataset_path)
    # Take 50 samples for a quick but accurate benchmark
    test_samples = dataset.select(range(50))
    print(f"✅ Loaded {len(test_samples)} ground-truth samples from your local disk.")

    print("\n[2] Performing Inference & Comparison...")
    print("-" * 75)
    print(f"{'#':<3} | {'Ground Truth (Hindi)':<30} | {'AI Prediction':<30} | {'Score'}")
    print("-" * 75)

    total_score = 0
    start_time = time.time()

    for i, row in enumerate(test_samples):
        # Auto-detect column names (sometimes 'en'/'hi', sometimes 'src'/'tgt')
        keys = list(row.keys())
        en_key = 'en' if 'en' in keys else ('src' if 'src' in keys else keys[0])
        hi_key = 'hi' if 'hi' in keys else ('tgt' if 'tgt' in keys else keys[1])
        
        english_text = row[en_key]
        ground_truth_hindi = row[hi_key]

        # AI Translation
        tokenizer.src_lang = "eng_Latn"
        inputs = tokenizer(english_text, return_tensors="pt")
        translated_tokens = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids("hin_Deva"), max_length=128)
        prediction = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]

        # Calculate Similarity Score against Ground Truth
        score = calculate_accuracy(ground_truth_hindi, prediction)
        total_score += score

        print(f"{i+1:<3} | {ground_truth_hindi[:28]:<30} | {prediction[:28]:<30} | {score:.1f}%")

    end_time = time.time()
    avg_accuracy = total_score / len(test_samples)

    print("\n" + "="*75)
    print(f"🏆 FINAL DATASET ACCURACY: {avg_accuracy:.2f}%")
    print(f"⏱️ Total Testing Time   : {end_time - start_time:.2f} seconds")
    print(f"📈 Evaluation Method     : String Similarity Index (Ground Truth Match)")
    print("="*75)

if __name__ == "__main__":
    run_actual_dataset_test()
