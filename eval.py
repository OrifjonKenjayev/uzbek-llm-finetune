import argparse, json, re, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default=None, help="path to LoRA adapter; omit for the base model")
ap.add_argument("--out", required=True)
args = ap.parse_args()

MODEL = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
model.eval()

# ---- 1. Belebele reading comprehension (multiple choice) ----
choice_ids = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(1, 5)]
def mc_prompt(ex):
    q = (f"Matn: {ex['flores_passage']}\n\nSavol: {ex['question']}\n\n"
         f"1) {ex['mc_answer1']}\n2) {ex['mc_answer2']}\n3) {ex['mc_answer3']}\n4) {ex['mc_answer4']}\n\n"
         "Faqat to'g'ri javob raqamini yozing (1, 2, 3 yoki 4).")
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def belebele(lang, bs=16):
    ds = load_dataset("facebook/belebele", lang, split="test")
    correct = 0
    for i in range(0, len(ds), bs):
        exs = [ds[j] for j in range(i, min(i + bs, len(ds)))]
        enc = tok([mc_prompt(e) for e in exs], return_tensors="pt", padding=True).to("cuda")
        pred = model(**enc).logits[:, -1, choice_ids].argmax(-1).cpu() + 1
        correct += (pred == torch.tensor([int(e["correct_answer_num"]) for e in exs])).sum().item()
    return correct / len(ds)

# ---- 2. Language mixing on open-ended Uzbek questions ----
CJK = re.compile(r'[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]')
CYR = re.compile(r'[\u0400-\u04FF]')
prompts = json.load(open("/home/shadeform/prompts.json", encoding="utf-8"))

@torch.no_grad()
def generate(prompts, bs=16, max_new_tokens=300):
    outs = []
    for i in range(0, len(prompts), bs):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs

answers = generate(prompts)
results = {
    "model": args.adapter or MODEL,
    "belebele_uzn_Latn": belebele("uzn_Latn"),
    "belebele_eng_Latn": belebele("eng_Latn"),
    "cjk_mixing_rate": sum(bool(CJK.search(a)) for a in answers) / len(answers),
    "cyrillic_mixing_rate": sum(bool(CYR.search(a)) for a in answers) / len(answers),
    "samples": dict(zip(prompts, answers)),
}
json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print({k: v for k, v in results.items() if k != "samples"})
