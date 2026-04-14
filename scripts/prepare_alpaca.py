from datasets import load_dataset, DatasetDict

dataset = load_dataset("yahma/alpaca-cleaned")

def normalize(example):
    return {
        "instruction": example.get("instruction", "").strip(),
        "input": example.get("input", "").strip(),
        "output": example.get("output", "").strip()
    }

dataset = dataset.map(normalize)

split = dataset["train"].train_test_split(test_size=0.02, seed=42)

alpaca_data = DatasetDict({
    "train": split["train"],
    "test": split["test"]
})

alpaca_data.save_to_disk("data/alpaca_cleaned")

print(alpaca_data)
print("Saved to data/alpaca_cleaned")
