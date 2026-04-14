import json
import random
import os

random.seed(42)

with open("data/json_teacher/teacher_dataset.json", "r") as f:
    data = json.load(f)

random.shuffle(data)

split_idx = max(1, int(len(data) * 0.8))
train = data[:split_idx]
test = data[split_idx:]

os.makedirs("data/json_teacher_split", exist_ok=True)

with open("data/json_teacher_split/train.json", "w") as f:
    json.dump(train, f, indent=2)

with open("data/json_teacher_split/test.json", "w") as f:
    json.dump(test, f, indent=2)

print("train =", len(train))
print("test =", len(test))
