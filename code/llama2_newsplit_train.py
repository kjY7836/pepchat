import os
import torch
from datasets import load_dataset
import transformers
from transformers import Trainer, default_data_collator
from transformers.training_args import TrainingArguments
from peft import LoraConfig, get_peft_model
import inspect

print("Transformers version:", transformers.__version__)
print("TrainingArguments 来自:", TrainingArguments.__module__)
print("TrainingArguments 源码位置:", inspect.getfile(TrainingArguments))


os.environ["WANDB_DISABLED"] = "true"


model_path = "/workspace/vicuna1/contrast/Llama-2-7b-chat-hf"
output_path = "./model-newsplit"
max_length = 256


is_bf16_supported = torch.cuda.is_bf16_supported()
print(f"BF16 supported: {is_bf16_supported}")

try:
    model = transformers.LlamaForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if is_bf16_supported else torch.float16,
        attn_implementation="flash_attention_2",
    )
except (ValueError, RuntimeError):

    model = transformers.LlamaForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if is_bf16_supported else torch.float16,
    )

tokenizer = transformers.LlamaTokenizer.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
model.config.pad_token_id = tokenizer.pad_token_id
model.config.eos_token_id = tokenizer.eos_token_id


model.enable_input_require_grads()
model.config.use_cache = False
if not is_bf16_supported:
    for name, module in model.named_modules():
        if "norm" in name:
            module.to(torch.float32)

lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


DEFAULT_SYSTEM_PROMPT = """You are a helpful, respectful and honest assistant. Always answer as helpfully as possible. If a question involves biological or chemical domain knowledge, provide professional and accurate analysis."""

def tokenize_function(examples):
    instruction = examples["instruction"]
    input_text = examples.get("input") or ""

    if input_text.strip():
        user_content = f"{instruction}\n\nContext:\n{input_text.strip()}"
    else:
        user_content = instruction

    prompt = f"[INST] <<SYS>>\n{DEFAULT_SYSTEM_PROMPT}\n<</SYS>>\n\n{user_content} [/INST] "
    response = examples["output"] + tokenizer.eos_token


    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length - 1,
    )["input_ids"]
    remaining_length = max_length - len(prompt_ids)

    response_ids = tokenizer(
        response,
        add_special_tokens=False,
        truncation=True,
        max_length=remaining_length,
    )["input_ids"]

    input_ids = prompt_ids + response_ids
    attention_mask = [1] * len(input_ids)
    labels = ([-100] * len(prompt_ids)) + response_ids

    pad_length = max_length - len(input_ids)
    if pad_length > 0:
        input_ids += [tokenizer.pad_token_id] * pad_length
        attention_mask += [0] * pad_length
        labels += [-100] * pad_length

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


raw_datasets = load_dataset(
    "json",
    data_files={"train": "enhanced_train.json", "validation": "val.json"}
)
train_data = raw_datasets["train"].map(tokenize_function, remove_columns=["instruction", "input", "output"])
eval_data = raw_datasets["validation"].map(tokenize_function, remove_columns=["instruction", "input", "output"])


training_args = TrainingArguments(
    output_dir=output_path,
    per_device_train_batch_size=32,    
    gradient_accumulation_steps=4,     
    num_train_epochs=7,
    learning_rate=2e-4,
    bf16=is_bf16_supported,
    fp16=not is_bf16_supported,
    max_grad_norm=0.3,
    weight_decay=0.0,

    logging_steps=50,
    save_strategy="steps",
    save_steps=1000,
    eval_strategy="steps",
    eval_steps=1000,
    save_total_limit=3,
    load_best_model_at_end=True,
    save_on_each_node=True,
    report_to=[],                      

    lr_scheduler_type="cosine",
    warmup_ratio=0.05,                  

    gradient_checkpointing=True,       
    ddp_find_unused_parameters=False,   
    dataloader_num_workers=8,
    dataloader_pin_memory=True,
)


trainer = Trainer(
    model=model,
    train_dataset=train_data,
    eval_dataset=eval_data,
    args=training_args,
    data_collator=default_data_collator,
)


trainer.train()


model.save_pretrained(output_path)
print(f"模型已保存至: {output_path}")
