import json
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "microsoft/phi-3-mini-4k-instruct"
TEST_FILE = "data/json_teacher_split/test.json"

def load_model(adapter_path=None):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        load_in_4bit=True,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        attn_implementation="eager"
    )

    model = base_model if adapter_path is None else PeftModel.from_pretrained(base_model, adapter_path)
    return tokenizer, model

def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=120)
    return tokenizer.decode(out[0], skip_special_tokens=True)

def extract_json_block(text):
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    return None

def is_valid_json(text):
    try:
        json.loads(text)
        return True
    except Exception:
        return False

dataset = load_dataset("json", data_files={"test": TEST_FILE})["test"]

checkpoints = {
    "checkpoint0_base": None,
    "checkpoint1_stage1": "models/stage1_10k",
    "checkpoint2_stage2": "models/stage2_json",
}

results = {}

for name, adapter in checkpoints.items():
    tokenizer, model = load_model(adapter)
    valid = 0
    total = len(dataset)

    for ex in dataset:
        prompt = f"<|user|>\nInstruction: {ex['instruction']}\n\nInput: {ex['input']}\n<|assistant|>\n"
        output = generate(model, tokenizer, prompt)
        candidate = extract_json_block(output)
        if candidate and is_valid_json(candidate):
            valid += 1

    results[name] = {
        "valid_json": valid,
        "total": total,
        "validity_rate": round(valid / total, 4) if total else 0.0
    }

print(json.dumps(results, indent=2))

with open("outputs/json_validity_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Saved outputs/json_validity_results.json")
