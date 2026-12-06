"""Execute the compact Qwen CQAS evaluation with frozen sample and dialogue manifests."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import re
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from heldout import Encoder, save_json
from run_retrieval_pilot import corpus, load_dataset, token_length_function


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
ANSWER_LIMIT = 48
REWRITE_LIMIT = 40
INPUT_LIMIT = 8192
RETRIEVAL_DEPTH = 5
SINGLE_CONFIGS = {"S0": None, "S1": "bm25", "S2": "e5", "S3": "biomedical"}

SINGLE = (
    "You are answering a research question about a published biomedical study. "
    "Begin with Label: yes, Label: no, or Label: maybe. Choose maybe for an uncertain or mixed result. "
    "Then write Reason: followed by one short sentence explaining your answer. "
    "Discuss the report as a study and avoid personal medical advice."
)
GUIDANCE = {
    False: "Use your knowledge of the question.",
    True: "Use the supplied abstract passages as evidence. Preserve the study population and outcome.",
}
DIALOGUE = (
    "Answer a question about the methods or results of a specific published study. Use the conversation to "
    "identify the intended study and subgroup. Use only the retrieved passages as evidence. "
    "Return a single line in one of three formats. "
    "ANSWER: <number> [P1] if the requested number is supported. Replace P1 with the supporting passage ID. "
    "CLARIFY: <short question> if the intended study or group is ambiguous. "
    "INSUFFICIENT: <missing detail> if the requested number is not supported by the passages for that study. "
    "Give just the requested number for an ANSWER, with its identifier."
)
REWRITE = (
    "Rewrite the final question as one concise, standalone search query about a specific study. "
    "Include the study topic and relevant group or comparison from the conversation. "
    "Use the most recent topic and corrections. If it is ambiguous, retain the candidate topics or groups "
    "without choosing between them. Return just the search query. Give no answer."
)
LABEL_RE = re.compile(r"^\s*(?:[*#]+\s*)?(?:label\s*[:=-]\s*(?:\*\*)?)?(yes|no|maybe)\b", re.I)
STATUS_RE = re.compile(r"^\s*(?:\*\*)?(answer|clarify|insufficient)\s*[:=-]\s*(?:\*\*)?", re.I)


class Generator:
    def __init__(self, model_dir, threads):
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        args = {"trust_remote_code": False}
        if (model_dir / "config.json").exists():
            source = model_dir
            args["local_files_only"] = True
        else:
            source = MODEL_ID
            args["revision"] = MODEL_REVISION
        self.tokenizer = AutoTokenizer.from_pretrained(source, **args)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.bfloat16, **args)
        self.model.eval()

    @torch.inference_mode()
    def run(self, messages, max_new_tokens):
        prompts = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        if batch["input_ids"].shape[1] > INPUT_LIMIT:
            raise ValueError(f"Prompt exceeded {INPUT_LIMIT} tokens after context assembly.")
        start = time.perf_counter()
        out = self.model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens,
                                  temperature=1.0, top_p=1.0, top_k=50,
                                  pad_token_id=self.tokenizer.pad_token_id)
        elapsed = time.perf_counter() - start
        generated = out[:, batch["input_ids"].shape[1]:]
        return [text.strip() for text in self.tokenizer.batch_decode(generated, skip_special_tokens=True)], elapsed


def sources(numbered):
    return "\n\n".join(f"[{label}] {item[2]}" for label, item in numbered)


def assign_ids(passages):
    return [(f"P{i}", item) for i, item in enumerate(passages, 1)]


def await_rankings(root, method, pmids, passages):
    path = root / f"{method}_top10.csv"
    deadline = time.monotonic() + 1000
    while time.monotonic() < deadline:
        if path.exists():
            grouped = defaultdict(list)
            with path.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    if row["query_pmid"] in pmids and row["rank"] and int(row["rank"]) <= RETRIEVAL_DEPTH:
                        grouped[row["query_pmid"]].append(passages[row["passage_id"]])
            if len(grouped) == len(pmids):
                return grouped
        time.sleep(4)
    raise TimeoutError(f"Rankings have not reached {len(pmids)} questions for {method}")


def single_turn(args, generator, records, passages, pmids):
    for config in args.configs:
        method = SINGLE_CONFIGS[config]
        path = args.output_dir / f"{config}_answers.jsonl"
        rankings = await_rankings(args.output_dir, method, set(pmids), passages) if method else {}
        print(f"{config}: {len(pmids)} scheduled questions", flush=True)
        with path.open("w", encoding="utf-8") as out:
            for offset in range(0, len(pmids), args.batch_size):
                ids = pmids[offset:offset + args.batch_size]
                evidence = [assign_ids(rankings.get(pmid, [])) for pmid in ids]
                batch = []
                for pmid, numbered in zip(ids, evidence, strict=True):
                    content = "Question: " + records[pmid]["QUESTION"]
                    if method:
                        content += "\n\nAbstract passages:\n" + sources(numbered)
                    batch.append([{"role": "system", "content": SINGLE + " " + GUIDANCE[bool(method)]},
                                  {"role": "user", "content": content}])
                error = None
                try:
                    outputs, elapsed = generator.run(batch, ANSWER_LIMIT)
                except Exception as exc:
                    error = str(exc)
                    outputs, elapsed = [""] * len(ids), None
                for pmid, numbered, raw in zip(ids, evidence, outputs, strict=True):
                    pred = LABEL_RE.match(raw)
                    line = {
                        "configuration": config, "question_pmid": pmid,
                        "reference_label": records[pmid]["final_decision"], "question": records[pmid]["QUESTION"],
                        "supplied_passage_ids": [p[0] for _, p in numbered],
                        "generated_answer": raw, "predicted_label": pred.group(1).lower() if pred else None,
                        "format_valid": bool(pred), "execution_error": error,
                        "batch_seconds": elapsed, "batch_size": len(ids),
                    }
                    out.write(json.dumps(line, ensure_ascii=False) + "\n")
                out.flush()
                print(config, offset + len(ids), "of", len(pmids), round(elapsed, 2) if elapsed else error, flush=True)


def rewrite_question(generator, item):
    prompt = [{"role": "system", "content": REWRITE}, *item["history"], {"role": "user", "content": item["question"]}]
    [prediction], elapsed = generator.run([prompt], REWRITE_LIMIT)
    query = prediction.splitlines()[0].strip() if prediction else ""
    query = re.sub(r"(?i)^(rewritten (?:query|question)|search query|query)\s*:\s*", "", query)
    fallback = len(query.split()) < 3
    return (item["question"] if fallback else query), prediction, elapsed, fallback


def dialogue_turns(args, generator, passages, data):
    idx = args.output_dir / "e5_vectors.npy"
    deadline = time.monotonic() + 1000
    while not idx.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("E5 vector index was not completed")
        time.sleep(4)
    vectors = np.load(idx)
    encoder = Encoder("e5", args.models_dir, args.threads)
    prompt_lookup = [(f"{item['dialogue_id']}.{item['turn']}", item) for item in data]
    path = args.output_dir / "dialogue_answers.jsonl"
    with path.open("w", encoding="utf-8") as out:
        for i, (turn_id, item) in enumerate(prompt_lookup, 1):
            # Alternating order reduces confounding due to warm-up and host load.
            configs = ("C2", "C3") if i % 2 else ("C3", "C2")
            for config in configs:
                started = time.perf_counter()
                error = None
                question = item["question"]
                query, raw_query, rewrite_duration, fallback = question, None, 0.0, False
                numbered = []
                retrieval_duration = answer_duration = None
                raw = ""
                try:
                    if config == "C3":
                        query, raw_query, rewrite_duration, fallback = rewrite_question(generator, item)
                    now = time.perf_counter()
                    scores = encoder.encode([query], "query")[0] @ vectors.T
                    top5 = np.argsort(-scores, kind="stable")[:RETRIEVAL_DEPTH]
                    numbered = assign_ids([passages[j] for j in top5])
                    retrieval_duration = time.perf_counter() - now
                    msg = [{"role": "system", "content": DIALOGUE}, *item["history"],
                           {"role": "user", "content": "Question: " + question + "\n\nAbstract passages:\n"
                            + sources(numbered)}]
                    [raw], answer_duration = generator.run([msg], ANSWER_LIMIT)
                except Exception as exc:
                    error = str(exc)
                elapsed = time.perf_counter() - started
                matched = STATUS_RE.match(raw)
                prefix = matched.group(1).lower() if matched else None
                citations = re.findall(r"\bP\d+\b", raw)
                out.write(json.dumps({
                    "configuration": config, "dialogue_id": item["dialogue_id"], "turn": item["turn"],
                    "turn_id": turn_id, "query": query, "raw_rewrite": raw_query, "fallback": fallback,
                    "supplied": [{"prompt_id": a, "passage_id": p[0], "source_pmid": p[1]}
                                 for a, p in numbered],
                    "generated_answer": raw, "response_status": prefix, "citations": citations,
                    "rewrite_seconds": rewrite_duration, "retrieval_seconds": retrieval_duration,
                    "generation_seconds": answer_duration, "end_to_end_seconds": elapsed,
                    "execution_error": error,
                }, ensure_ascii=False) + "\n")
                out.flush()
                print(i, turn_id, config, round(elapsed, 2), raw[:100] if not error else error, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("single", "dialogue"))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--configs", nargs="+", choices=tuple(SINGLE_CONFIGS), default=list(SINGLE_CONFIGS))
    args = p.parse_args()
    records, _ = load_dataset(args.data_dir)
    length, _ = token_length_function(args.models_dir, False)
    passages = corpus(records, length, 200)
    samples = json.loads((args.output_dir / "sample_manifest.json").read_text())
    saves = {s: hashlib.sha256((args.output_dir / s).read_bytes()).hexdigest()
             for s in ["sample_manifest.json", "dialogue_manifest.json"] if (args.output_dir / s).exists()}
    save_json(args.output_dir / f"{args.stage}_config.json", {
        "checkpoint": MODEL_ID, "revision": MODEL_REVISION, "precision": "bfloat16", "device": "CPU",
        "torch": torch.__version__, "transformers": transformers_version, "python": platform.python_version(),
        "system": platform.system(), "threads": args.threads, "single_batch_size": args.batch_size,
        "sample_sha256": saves, "sampling": "greedy", "input_limit": INPUT_LIMIT,
        "answer_limit": ANSWER_LIMIT, "rewrite_limit": REWRITE_LIMIT, "evidence_depth": RETRIEVAL_DEPTH,
        "single_prompt": SINGLE, "single_evidence_guidance": GUIDANCE, "dialogue_prompt": DIALOGUE,
        "rewrite_prompt": REWRITE, "single_configurations": SINGLE_CONFIGS,
    })
    generator = Generator(args.model_dir, args.threads)
    if args.stage == "single":
        single_turn(args, generator, records, {p[0]: p for p in passages}, samples["generation_pmids"])
    else:
        dialogue_turns(args, generator, passages, json.loads((args.output_dir / "dialogue_manifest.json").read_text()))


if __name__ == "__main__":
    main()
