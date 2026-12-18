import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUT = "/home/shadeform/qwen2.5-7b-uz-lora"

ds = load_from_disk("/home/shadeform/uz_sft")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa")

lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                  target_modules="all-linear", task_type="CAUSAL_LM")

cfg = SFTConfig(
    output_dir=OUT,
    num_train_epochs=1,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,      # effective batch = 32
    per_device_eval_batch_size=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=50,
    max_length=1024,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    eval_strategy="steps", eval_steps=200,
    save_steps=200, save_total_limit=2,
    report_to="none",
)

trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["test"],
                     processing_class=tok, peft_config=lora)
trainer.train()
trainer.save_model(OUT)
tok.save_pretrained(OUT)
print("TRAINING DONE ->", OUT)
