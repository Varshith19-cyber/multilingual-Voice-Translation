from datasets import load_dataset

dataset = load_dataset("ai4bharat/samanantar", "hi", split="train[:10000]")
dataset.save_to_disk("samanantar_subset")

print("Downloaded successfully!")