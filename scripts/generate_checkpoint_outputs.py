import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "microsoft/phi-3-mini-4k-instruct"

prompts = [
    "<|user|>\nInstruction: Explain overfitting in simple words.\n<|assistant|>\n",
    "<|user|>\nInstruction: Extract the requested information from the text and return only valid JSON.\n\nInput: Text: Alice works at Google in New York. Her email is alice@gmail.com.\n<|assistant|>\n",
    "<|user|>\nInstruction: Classify the text into one of the allowed labels and return only valid JSON.\n\nInput: Text: I loved this movie. Allowed labels: positive, negative, neutral.\n<|assistant|>\n"
]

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

def run_model(name, adapter_path=None):
    tokenizer, model = load_model(adapter_path)
    outputs = []
    for p in prompts:
        inputs = tokenizer(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120)
        outputs.append(tokenizer.decode(out[0], skip_special_tokens=True))
    return {"checkpoint": name, "outputs": outputs}

results = []
results.append(run_model("checkpoint0_base", None))
results.append(run_model("checkpoint1_stage1", "models/stage1_10k"))
results.append(run_model("checkpoint2_stage2", "models/stage2_json"))

with open("outputs/checkpoint_outputs.json", "w") as f:
    json.dump(results, f, indent=2)

print("Saved outputs to outputs/checkpoint_outputs.json")
