# Uzbek Qwen2.5-7B: LoRA fine-tuning for a low-resource language

Fine-tuning **Qwen2.5-7B-Instruct** to understand and write Uzbek better, using LoRA on ~65K cleaned Uzbek instruction examples, trained on a single GPU in ~3.3 hours.

🤗 **Model:** [OrifjonKenjayev/qwen2.5-7b-uzbek-lora](https://huggingface.co/OrifjonKenjayev/qwen2.5-7b-uzbek-lora)

📄 **Paper:** this model is evaluated in [UzEval-CS: Do Language Models Understand Uzbek as It Is Actually Spoken?](https://github.com/OrifjonKenjayev/uzeval-cs/blob/main/paper/uzeval_cs_paper.pdf) (preprint, DOI [10.5281/zenodo.25422255](https://doi.org/10.5281/zenodo.25422255))

## Use it for free, offline

- **Open weights, free to download:** the model files on Hugging Face are public. No API key or subscription is needed.
- **Runs on your own computer, no GPU required:** after the one-time download it runs locally without internet, so your text stays on your machine.
- **One command** with [Ollama](https://ollama.com):

```bash
ollama run hf.co/OrifjonKenjayev/qwen2.5-7b-uzbek-GGUF:Q4_K_M
```

| File | Download size | Note |
|---|---|---|
| `Q4_K_M` | 4.7 GB | Smaller and faster; good default |
| `Q8_0` | 8.1 GB | Closer to the original quality; needs more RAM |

You need somewhat more free RAM than the file size. The GGUF files also work in other llama.cpp-based apps (for example LM Studio).

**License:** free for personal, research and educational use. The training data includes Alpaca-derived data (CC BY-NC 4.0), so the model is **not for commercial use**. See [License](#license).

## Results

Evaluated on [Belebele](https://huggingface.co/datasets/facebook/belebele) (Meta), a 900-question reading-comprehension benchmark the model never saw during training.

| Metric | Qwen2.5-7B-Instruct | **This model** | Δ |
|---|---|---|---|
| Belebele, Uzbek (`uzn_Latn`) | 60.7% | **74.4%** | **+13.8 pts** |
| Belebele, English (`eng_Latn`) | 92.2% | **92.7%** | +0.4 pts |
| English-Uzbek gap | 31.5 pts | **18.2 pts** | −42% |
| Held-out SFT loss (step 200 → end) | 1.441 | **1.008** | −30% |

**Key takeaways**
- Uzbek reading comprehension improved by **13.8 points** while English stayed the same, so there was **no catastrophic forgetting**.
- Fluency and grammar improved clearly. The base model often drifts into other languages; for example, it answered *"Fotosintez nima?"* entirely in **Spanish**, while the fine-tuned model answers in fluent, accurate Uzbek.

### Example

> **Q:** Fotosintez nima?
>
> **Before:** *"Fotosintez es un proceso mediante el cual las plantas, algas y algunos tipos de bacterias utilizan la luz solar..."* (Spanish)
>
> **After:** *"Fotosintez - bu o'simliklar, suv o'tlari va ba'zi bakteriyalar quyosh nuridan energiya olish uchun karbonat angidrid va suvni glyukoza va kislorodga aylantirish jarayonidir..."*

All 30 before/after generations are in [`results/`](results/).

## Data

| Source | Description |
|---|---|
| [UAzimov/uzbek-instruct-llm](https://huggingface.co/datasets/UAzimov/uzbek-instruct-llm) | Uzbek translation of Databricks Dolly (~14K) |
| [saillab/alpaca-uzbek-cleaned](https://huggingface.co/datasets/saillab/alpaca-uzbek-cleaned) | Uzbek translation of Stanford Alpaca (~52K) |

**Cleaning** ([`prepare_data.py`](prepare_data.py)): normalized empty fields (`"nan"`), merged Dolly context into the prompt, removed rows with CJK or Cyrillic text, dropped very long rows, deduplicated by question → **65,401 train / 500 held-out**.

**Deliberately excluded:** `saillab/alpaca_uzbek_taco`. Every answer follows an *English → Uzbek* pivot format ("Response in English: …"), which would train the model to **mix languages**, the exact problem this project targets.

## Training

[`train.py`](train.py), using TRL `SFTTrainer` with PEFT LoRA:

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-7B-Instruct (bf16) |
| LoRA | r=32, α=64, dropout 0.05, all linear layers |
| Loss | Completion-only (answers, not prompts) |
| Optimizer | lr 2e-4, cosine, 50 warmup steps |
| Batch | 8 × 4 grad. accum. = 32, max length 1024 |
| Epochs / steps | 1 / 2,037 |
| Hardware | 1× NVIDIA RTX PRO 6000 Blackwell (96 GB) |
| Time | 3 h 18 min |

## Evaluation method

[`eval.py`](eval.py):
- **Belebele:** zero-shot, Uzbek instruction prompt, prediction = argmax of next-token logits over `1`–`4`.
- **Open-ended generation:** 30 everyday Uzbek questions ([`prompts.json`](prompts.json)), greedy decoding, saved for side-by-side review.

### Uzbek–Russian code-switching ([UzEval-CS](https://github.com/OrifjonKenjayev/uzeval-cs))

Many Uzbeks mix Russian into Uzbek mid-sentence. On the UzEval-CS benchmark (1,101 questions on real code-switched sentences, each also given as clean Uzbek and clean Russian), the fine-tune is the second-best of 8 independent open 7–12B models:

| Input | Qwen2.5-7B-Instruct | **This model** |
|---|---|---|
| Mixed Uzbek–Russian (original) | 74.5% | **87.2%** |
| Clean Uzbek | 80.8% | **91.8%** |
| Clean Russian | 87.6% | **95.9%** |
| Code-switching penalty (clean Uzbek − mixed) | +6.4 | **+4.6** [95% CI +2.9, +6.4] |

The fine-tune helps on mixed speech too, but does not remove the penalty. Details in the [paper](https://doi.org/10.5281/zenodo.25422255).

## Limitations (honest findings)

- **Fluency improved, knowledge did not.** The training data is *translated* English data, so it contains almost no Uzbekistan-specific knowledge. The model still makes up facts about local topics (e.g. Tashkent's population, how *osh* is cooked).
- **Repetition with greedy decoding.** One generation got stuck in a loop. Use `repetition_penalty≈1.1` with sampling in practice.
- **Language-mixing metric was too narrow.** It only detected CJK/Cyrillic characters and missed the base model's Spanish answer. A proper language-ID model (e.g. fastText `lid.176`) would measure this correctly.
- Belebele is multiple choice, so it measures comprehension, not generation quality.

## Future work

- Add **native Uzbek** data (news, Wikipedia, government Q&A) for local knowledge
- Language-ID-based code-switching metric, plus human evaluation of fluency
- Faster training: GPU memory use was only ~25/96 GB, so disabling gradient checkpointing and raising the batch size could cut training time by ~30%
- DPO / preference tuning to reduce repetition and hallucination

## Reproduce

```bash
pip install -r requirements.txt
python prepare_data.py
python train.py
python eval.py --out results/base.json
python eval.py --adapter /path/to/adapter --out results/finetuned.json
```

## License

Code: MIT. The model is trained on Alpaca-derived data (CC BY-NC 4.0), so **the adapter is for non-commercial use**.

## Run it on your own computer

Quantized GGUF builds (no GPU needed): [OrifjonKenjayev/qwen2.5-7b-uzbek-GGUF](https://huggingface.co/OrifjonKenjayev/qwen2.5-7b-uzbek-GGUF)

~~~bash
ollama run hf.co/OrifjonKenjayev/qwen2.5-7b-uzbek-GGUF:Q4_K_M
~~~

## Citation

If you use this model, please cite the paper it is evaluated in:

```bibtex
@misc{kenjayev2026uzevalcs,
  title     = {UzEval-CS: Do Language Models Understand Uzbek as It Is Actually Spoken? A Benchmark for Uzbek--Russian Code-Switching},
  author    = {Kenjayev, Orifjon},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25422255},
  url       = {https://doi.org/10.5281/zenodo.25422255}
}
```
