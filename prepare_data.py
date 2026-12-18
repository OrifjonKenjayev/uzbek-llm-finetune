"""Build the Uzbek SFT dataset: Dolly-uz + Alpaca-uz, cleaned and deduplicated."""
import re
import pandas as pd
from datasets import load_dataset, concatenate_datasets

CJK = re.compile(r'[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]')
CYR = re.compile(r'[\u0400-\u04FF]')

def clean(s):
    s = "" if s is None else str(s).strip()
    return "" if s.lower() in ("nan", "none") else s

def from_dolly(ex):
    m = {x["role"]: clean(x["content"]) for x in ex["messages"]}
    q, ctx = m.get("user", ""), m.get("system", "")
    return {"q": f"{q}\n\n{ctx}" if ctx else q, "a": m.get("assistant", ""), "source": "dolly-uz"}

def from_alpaca(ex):
    ins, inp = clean(ex["instruction"]), clean(ex["input"])
    return {"q": f"{ins}\n\n{inp}" if inp else ins, "a": clean(ex["output"]), "source": "alpaca-uz"}

def ok(ex):
    q, a = ex["q"], ex["a"]
    return bool(q and a) and not CJK.search(q + a) and len(CYR.findall(q + a)) <= 5 and len(q) + len(a) <= 6000

if __name__ == "__main__":
    dolly = load_dataset("UAzimov/uzbek-instruct-llm", split="train")
    alp = load_dataset("saillab/alpaca-uzbek-cleaned")
    alp = concatenate_datasets([alp["train"], alp["test"]])
    data = concatenate_datasets([
        dolly.map(from_dolly, remove_columns=dolly.column_names),
        alp.map(from_alpaca, remove_columns=alp.column_names),
    ]).filter(ok)
    data = data.select(data.to_pandas().drop_duplicates(subset=["q"]).index.tolist())
    print("Examples:", len(data), pd.Series(data["source"]).value_counts().to_dict())
    data = data.map(lambda ex: {"prompt": [{"role": "user", "content": ex["q"]}],
                                "completion": [{"role": "assistant", "content": ex["a"]}]},
                    remove_columns=["q", "a", "source"])
    data.train_test_split(test_size=500, seed=42).save_to_disk("/home/shadeform/uz_sft")
