import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import PeftModel, prepare_model_for_kbit_training

BASE_MODEL = "microsoft/phi-3-mini-4k-instruct"
STAGE1_ADAPTER = "models/stage1_10k"
OUTPUT_DIR = "models/stage2_json"
MAX_LENGTH = 1024

dataset = load_dataset("json", data_files={"train": "data/json_teacher_split/train.json"})
train_dataset = dataset["train"]

def build_prompt(example):
    instruction = example["instruction"].strip()
    input_text = example["input"].strip()
    output = example["output"].strip()
    text = f"<|user|>\nInstruction: {instruction}\n\nInput: {input_text}\n<|assistant|>\n{output}"
    return {"text": text}

train_dataset = train_dataset.map(build_prompt)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=train_dataset.column_names
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
    attn_implementation="eager"
)

base_model.config.use_cache = False
base_model = prepare_model_for_kbit_training(base_model)

model = PeftModel.from_pretrained(base_model, STAGE1_ADAPTER, is_trainable=True)
model.print_trainable_parameters()

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1e-5,
    num_train_epochs=1,
    logging_steps=5,
    save_strategy="steps",
    save_steps=20,
    save_total_limit=2,
    fp16=True,
    report_to="none",
    remove_unused_columns=False,
    dataloader_num_workers=0
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    data_collator=data_collator,
)

trainer.train()

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"Stage 2 model saved to {OUTPUT_DIR}")
