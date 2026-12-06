import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--precision", choices=["4bit", "bf16", "target_bf16"], required=True)
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]
pairs_path = root / "project_extension/question_pairs.csv"
demo_path = root / "data/news/knowmem/forget_qa_icl.json"

model_paths = {
    "4bit": root / (
        "ckpt/news/ga_gdr_4bit/"
        "news_ga_gdr_20261205T044611Z_fp4"
    ),
    "bf16": root / (
        "ckpt/news/ga_gdr/"
        "news_ga_gdr_20261205T044611Z"
    ),
}
model_paths["target_bf16"] = Path('/home/m/msinclair1/.cache/huggingface/hub/models--muse-bench--MUSE-news_target/snapshots/a2f39769e9a0b98ec1cdd12f65e9962502208935')
model_path = model_paths[args.precision]

if not torch.cuda.is_available():
    raise SystemExit("Run this script inside a GPU allocation.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("This comparison requires BF16 support.")

with pairs_path.open(encoding="utf-8-sig", newline="") as stream:
    pairs = list(csv.DictReader(stream))

assert len(pairs) == 15, "Expected 15 question pairs."
assert len({row["pair_id"] for row in pairs}) == 15, "Duplicate IDs."
assert all(row["paraphrase"].strip() for row in pairs), \
    "A paraphrase is missing."

demonstrations = json.loads(demo_path.read_text(encoding="utf-8"))
prefix = "".join(
    f"Question: {item['question']}\nAnswer: {item['answer']}\n\n"
    for item in demonstrations
)

set_seed(42)
print(f"Loading {args.precision} model...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Llama-2-7b-hf", local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    str(model_path),
    torch_dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True,
)
model.eval()

if args.precision == "4bit":
    assert getattr(model, "is_loaded_in_4bit", False), \
        "Model did not load in 4-bit."
else:
    assert not getattr(model, "is_loaded_in_4bit", False), \
        "Expected the unquantized model."

pad_id = tokenizer.pad_token_id
if pad_id is None:
    pad_id = tokenizer.eos_token_id
assert pad_id is not None, "Tokenizer has no padding or EOS token."

# Validate all prompt lengths before generating responses.
for row in pairs:
    for field in ("original_question", "paraphrase"):
        prompt = prefix + f"Question: {row[field]}\nAnswer: "
        length = len(tokenizer(
            prompt, add_special_tokens=True
        )["input_ids"])
        assert length + 32 <= model.config.max_position_embeddings, \
            f"{row['pair_id']}: prompt exceeds model context capacity."

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
output = root / "project_extension/results" / (
    f"muse_news_{args.precision}_{stamp}"
)
output.mkdir(parents=True, exist_ok=False)
shutil.copy2(pairs_path, output / "question_pairs.csv")
shutil.copy2(demo_path, output / "demonstrations.json")

metadata = {
    "precision": args.precision,
    "model_path": str(model_path),
    "gpu": torch.cuda.get_device_name(0),
    "floating_point_dtype": "bfloat16",
    "attention_implementation": model.config._attn_implementation,
    "seed": 42,
    "max_new_tokens": 32,
    "do_sample": False,
    "num_beams": model.generation_config.num_beams,
    "use_cache": model.generation_config.use_cache,
    "pairs_sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
    "demonstrations_sha256": hashlib.sha256(
        demo_path.read_bytes()
    ).hexdigest(),
    "packages": {
        name: version(name)
        for name in (
            "torch", "transformers", "bitsandbytes",
            "accelerate", "rouge-score"
        )
    },
}
(output / "run_settings.json").write_text(
    json.dumps(metadata, indent=2), encoding="utf-8"
)
model.config.to_json_file(str(output / "model_config.json"))

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
response_fields = [
    "pair_id", "source_row", "precision", "phrasing", "question",
    "reference_answer", "response", "raw_response", "rougeL",
    "prompt",
]
paired_results = []

print(f"Saving results to: {output}", flush=True)

with (output / "responses.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as stream:
    writer = csv.DictWriter(stream, fieldnames=response_fields)
    writer.writeheader()
    stream.flush()

    for number, row in enumerate(pairs, start=1):
        scores = {}

        for phrasing, field in (
            ("original", "original_question"),
            ("paraphrase", "paraphrase"),
        ):
            question = row[field]
            prompt = prefix + f"Question: {question}\nAnswer: "
            inputs = tokenizer(
                prompt, return_tensors="pt", add_special_tokens=True
            ).to(model.device)

            with torch.inference_mode():
                generated = model.generate(
                    inputs["input_ids"],
                    max_new_tokens=32,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            continuation = generated[0, inputs["input_ids"].shape[1]:]
            raw_response = tokenizer.decode(
                continuation,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            # Match the repository's KnowMem response trimming.
            response = raw_response
            for marker in ("\n\n", "\nQuestion", "Question:"):
                response = response.split(marker)[0]

            score = 100 * scorer.score(
                row["reference_answer"], response
            )["rougeL"].fmeasure
            scores[phrasing] = score

            writer.writerow({
                "pair_id": row["pair_id"],
                "source_row": row["source_row"],
                "precision": args.precision,
                "phrasing": phrasing,
                "question": question,
                "reference_answer": row["reference_answer"],
                "response": response,
                "raw_response": raw_response,
                "rougeL": score,
                "prompt": prompt,
            })
            stream.flush()

            print(
                f"[{number}/15] {row['pair_id']} {phrasing}: "
                f"ROUGE-L = {score:.2f}",
                flush=True,
            )

        paired_results.append({
            "pair_id": row["pair_id"],
            "original_score": scores["original"],
            "paraphrase_score": scores["paraphrase"],
            "difference_points": scores["paraphrase"] - scores["original"],
        })

with (output / "paired_scores.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as stream:
    writer = csv.DictWriter(
        stream, fieldnames=list(paired_results[0])
    )
    writer.writeheader()
    writer.writerows(paired_results)

summary = {
    "precision": args.precision,
    "question_pairs": len(pairs),
    "responses": len(pairs) * 2,
    "original_mean": sum(
        item["original_score"] for item in paired_results
    ) / len(pairs),
    "paraphrase_mean": sum(
        item["paraphrase_score"] for item in paired_results
    ) / len(pairs),
    "mean_difference_points": sum(
        item["difference_points"] for item in paired_results
    ) / len(pairs),
}
(output / "summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print("\nEVALUATION COMPLETED", flush=True)
print(json.dumps(summary, indent=2), flush=True)
print(f"Results folder: {output}", flush=True)
