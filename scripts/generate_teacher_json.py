import json
import os
import re
import time
import requests

SEED_PATH = "prompts/json_tasks_seed_expanded.json"
CONFIG_PATH = "configs/teacher_api.json"
OUT_PATH = "data/json_teacher/teacher_dataset.json"

with open(SEED_PATH, "r") as f:
    seeds = json.load(f)
print("USING SEED FILE:", SEED_PATH)
print("NUMBER OF SEEDS LOADED:", len(seeds))

with open(CONFIG_PATH, "r") as f:
    cfg = json.load(f)

API_URL = cfg["api_url"]
API_KEY = cfg["api_key"]
MODEL = cfg["model"]

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

def call_teacher(system_prompt, user_prompt):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.0,
        "max_tokens": 300
    }
    r = requests.post(API_URL, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()

    if "choices" in data:
        return data["choices"][0]["message"]["content"].strip()
    if "output" in data:
        return data["output"].strip()

    raise ValueError(f"Unexpected API response format: {data}")

def extract_json_candidate(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()

    try:
        json.loads(text)
        return text
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end+1]
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            pass

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end+1]
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            pass

    return None

system_prompt = (
    "You are a strict JSON generator. "
    "Return only valid JSON. "
    "Do not include markdown fences. "
    "Do not include explanations. "
    "Do not include thoughts. "
    "Output must begin with { or [ and end with } or ]."
)

dataset = []

for i, seed in enumerate(seeds, 1):
    print(f"PROCESSING {i}/{len(seeds)} : {seed['task_type']}")
    user_prompt = (
        f"Task type: {seed['task_type']}\n"
        f"Instruction: {seed['instruction']}\n"
        f"Input: {seed['input']}\n"
        f"Schema hint: {seed['schema_hint']}\n"
        "Return only valid JSON."
    )

    raw_output = call_teacher(system_prompt, user_prompt)
    cleaned = extract_json_candidate(raw_output)

    if cleaned is None:
        retry_prompt = user_prompt + "\nIMPORTANT: Output ONLY raw JSON. No prose. No code fences."
        raw_output = call_teacher(system_prompt, retry_prompt)
        cleaned = extract_json_candidate(raw_output)

    if cleaned is not None:
        dataset.append({
            "instruction": seed["instruction"],
            "input": seed["input"],
            "output": cleaned,
            "task_type": seed["task_type"]
        })
    else:
        print(f"Skipping invalid JSON for task_type={seed['task_type']}")

    time.sleep(1)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w") as f:
    json.dump(dataset, f, indent=2)

print(f"Saved {len(dataset)} examples to {OUT_PATH}")
