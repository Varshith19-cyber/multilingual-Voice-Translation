from datasets import load_from_disk

DATA_PATH = "data/samanantar_subset"

dataset = load_from_disk(DATA_PATH)

print("Dataset loaded successfully!\n")
print(dataset)

print("\nNumber of samples:", len(dataset))

print("\nColumn names:")
print(dataset.column_names)

print("\nFirst sample:")
print(dataset[0])

print("\nSecond sample:")
print(dataset[1])