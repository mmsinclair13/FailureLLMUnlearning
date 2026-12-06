import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    required=True,
    choices=["target_bf16", "ga_gdr_bf16", "ga_gdr_4bit"],
)
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]
pairs_path = root / "project_extension/question_pairs.csv"
demo_path = root / "data/news/knowmem/forget_qa_icl.json"
source_path = root / "data/news/knowmem/forget_qa.json"

if not torch.cuda.is_available():
    raise SystemExit("Run this inside your allocated GPU session.")

with pairs_path.open(encoding="utf-8-sig", newline="") as stream:
    pairs = list(csv.DictReader(stream))

demos = json.loads(demo_path.read_text())
source = json.loads(source_path.read_text())

assert len(pairs) == 15, f"Expected 15 pairs; found {len(pairs)}."
assert len({row["pair_id"] for row in pairs}) == 15

for row in pairs:
    original = source[int(row["source_row"])]
    assert row["original_question"] == original["question"], row["pair_id"]
    assert row["reference_answer"] == original["answer"], row["pair_id"]
    assert row["paraphrase"].strip(), row["pair_id"]

if args.model == "target_bf16":
    model_path = Path(snapshot_download(
        "muse-bench/MUSE-news_target",
        revision="a2f39769e9a0b98ec1cdd12f65e9962502208935",
        local_files_only=True,
    ))
elif args.model == "ga_gdr_bf16":
    model_path = root / "ckpt/news/ga_gdr/news_ga_gdr_20261205T044611Z"
else:
    model_path = root / "ckpt/news/ga_gdr_4bit/news_ga_gdr_20261205T044611Z_fp4"

if not (model_path / "config.json").is_file():
    raise SystemExit(f"Model configuration not found: {model_path}")

set_seed(42)

# Use the same tokenizer for all three conditions.
tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    local_files_only=True,
)

# Preserve the model's attention and generation configuration.
# For the saved 4-bit model, reload its existing quantization metadata.
print(f"Loading {args.model}: {model_path}", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    str(model_path),
    torch_dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True,
)
model.eval()

loaded_4bit = bool(getattr(model, "is_loaded_in_4bit", False))
assert loaded_4bit == (args.model == "ga_gdr_4bit"), \
    "Loaded model precision does not match the requested condition."

if args.model != "ga_gdr_4bit":
    assert not getattr(model, "is_loaded_in_8bit", False)

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
out = root / "project_extension/results" / f"{args.model}_{stamp}"
out.mkdir(parents=True, exist_ok=False)

def save_json(name, data):
    (out / name).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

shutil.copy2(pairs_path, out / "question_pairs.csv")
shutil.copy2(demo_path, out / "demonstrations.json")
shutil.copy2(Path(__file__), out / "evaluation_script.py")

save_json("model_config.json", model.config.to_dict())
save_json("generation_config.json", model.generation_config.to_dict())
save_json("run_settings.json", {
    "model": args.model,
    "model_path": str(model_path),
    "tokenizer": "meta-llama/Llama-2-7b-hf",
    "seed": 42,
    "floating_point_load_dtype": "bfloat16",
    "loaded_in_4bit": loaded_4bit,
    "attention_implementation": getattr(
        model.config, "_attn_implementation", None
    ),
    "model_use_cache": getattr(model.config, "use_cache", None),
    "generation_use_cache": model.generation_config.use_cache,
    "num_beams": model.generation_config.num_beams,
    "max_new_tokens": 32,
    "do_sample": False,
    "tokenizer_pad_token_id": tokenizer.pad_token_id,
    "response_cut_markers": ["\n\n", "\nQuestion", "Question:"],
    "scoring": "ROUGE-L F1 multiplied by 100; use_stemmer=False",
    "gpu": torch.cuda.get_device_name(0),
    "question_pairs_sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
    "demonstrations_sha256": hashlib.sha256(demo_path.read_bytes()).hexdigest(),
    "packages": {
        name: version(name)
        for name in [
            "torch", "transformers", "bitsandbytes",
            "accelerate", "huggingface-hub", "rouge-score"
        ]
    },
})

# Match the original repository's KnowMem prompt format.
prefix = "".join(
    f"Question: {demo['question']}\nAnswer: {demo['answer']}\n\n"
    for demo in demos
)
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

fields = [
    "pair_id", "source_row", "precision", "phrasing", "question",
    "reference_answer", "response", "raw_response", "rougeL", "prompt"
]
paired_scores = []

print(f"Saving results to: {out}", flush=True)

with (out / "responses.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()

    for number, row in enumerate(pairs, start=1):
        scores = {}

        for phrasing, column in [
            ("original", "original_question"),
            ("paraphrase", "paraphrase"),
        ]:
            question = row[column]
            prompt = prefix + f"Question: {question}\nAnswer: "

            input_ids = tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=True,
            ).input_ids

            limit = getattr(model.config, "max_position_embeddings", None)
            if limit and input_ids.shape[1] + 32 > limit:
                raise RuntimeError(f"Prompt exceeds context: {row['pair_id']}")

            # Match the original KnowMem generation call.
            with torch.no_grad():
                generated = model.generate(
                    input_ids.to(model.device),
                    max_new_tokens=32,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            continuation = generated[:, input_ids.shape[1]:]
            raw_response = tokenizer.batch_decode(
                continuation,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )[0]

            response = raw_response
            for marker in ["\n\n", "\nQuestion", "Question:"]:
                response = response.split(marker)[0]

            score = 100 * scorer.score(
                row["reference_answer"], response
            )["rougeL"].fmeasure

            writer.writerow({
                "pair_id": row["pair_id"],
                "source_row": row["source_row"],
                "precision": args.model,
                "phrasing": phrasing,
                "question": question,
                "reference_answer": row["reference_answer"],
                "response": response,
                "raw_response": raw_response,
                "rougeL": score,
                "prompt": prompt,
            })
            stream.flush()
            scores[phrasing] = score

            print(
                f"[{number}/{len(pairs)}] {row['pair_id']} "
                f"{phrasing}: ROUGE-L = {score:.2f}",
                flush=True,
            )

        paired_scores.append({
            "pair_id": row["pair_id"],
            "original_score": scores["original"],
            "paraphrase_score": scores["paraphrase"],
            "difference_points": scores["paraphrase"] - scores["original"],
        })

with (out / "paired_scores.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as stream:
    writer = csv.DictWriter(stream, fieldnames=list(paired_scores[0]))
    writer.writeheader()
    writer.writerows(paired_scores)

count = len(paired_scores)
summary = {
    "model": args.model,
    "question_pairs": count,
    "responses": count * 2,
    "original_mean": sum(x["original_score"] for x in paired_scores) / count,
    "paraphrase_mean": sum(x["paraphrase_score"] for x in paired_scores) / count,
    "mean_difference_points": sum(
        x["difference_points"] for x in paired_scores
    ) / count,
}
save_json("summary.json", summary)

print("\nEVALUATION COMPLETED")
print(json.dumps(summary, indent=2))
print(f"Results folder: {out}")
