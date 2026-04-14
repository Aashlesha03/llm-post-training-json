from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "microsoft/phi-3-mini-4k-instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)

print("Model loaded successfully.")
print("CUDA available:", torch.cuda.is_available())

prompt = "<|user|>\nWrite one short sentence about machine learning.<|end|>\n<|assistant|>"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30)

print("\n=== MODEL OUTPUT ===")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
