"""Run the predeclared held-out retrieval sweep and save reusable embedding indexes."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter
import numpy as np

from .run_retrieval_pilot import BM25, DATA_HASHES, MODELS, corpus, development_sample, evaluate, load_dataset, token_length_function


def sample_by_label(records, ids, counts, seed):
    generator = random.Random(seed)
    grouped = defaultdict(list)
    for pmid in sorted(ids, key=int):
        grouped[records[pmid]["final_decision"]].append(pmid)
    selected = [pmid for label, n in counts.items() for pmid in generator.sample(grouped[label], n)]
    return sorted(selected, key=int)


def manifest(records, test_ids):
    cases = sample_by_label(records, test_ids, {"yes": 110, "no": 68, "maybe": 22}, 42)
    generation = sample_by_label(records, cases, {"yes": 22, "no": 14, "maybe": 4}, 43)
    audit = sample_by_label(records, generation, {"yes": 4, "no": 3, "maybe": 1}, 44)
    assert not set(cases) & set(development_sample(records, test_ids))
    return {
        "retrieval_pmids": cases, "generation_pmids": generation, "review_pmids": audit,
        "seeds": {"retrieval": 42, "generation": 43, "review": 44, "bootstrap": 42},
        "input_sha256": DATA_HASHES,
    }


class Encoder:
    def __init__(self, name, models_dir, threads):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        directory = models_dir / name
        self.name = name
        if (directory / "config.json").exists():
            location = directory
            args = {"local_files_only": True}
        else:
            location, revision = MODELS[name]
            args = {"revision": revision}
        self.tokenizer = AutoTokenizer.from_pretrained(location, trust_remote_code=False, **args)
        # The pinned biomedical repository predates safetensors. Explicitly choose
        # its bin file so Transformers cannot select a later conversion revision.
        self.model = AutoModel.from_pretrained(
            location, trust_remote_code=False, weights_only=True,
            use_safetensors=name != "biomedical", **args,
        )
        self.model.eval()

    def encode(self, texts, role):
        torch = self.torch
        if self.name == "e5":
            texts = [f"{role}: {text}" for text in texts]
        lengths = [len(t) for t in self.tokenizer(texts, truncation=True, max_length=512)["input_ids"]]
        order = sorted(range(len(texts)), key=lengths.__getitem__)
        matrix = np.empty((len(texts), self.model.config.hidden_size), np.float32)
        with torch.inference_mode():
            for start in range(0, len(texts), 12):
                ids = order[start:start + 12]
                batch = self.tokenizer([texts[i] for i in ids], max_length=512, padding=True,
                                       truncation=True, return_tensors="pt")
                mask = batch["attention_mask"].unsqueeze(-1)
                hidden = self.model(**batch).last_hidden_state
                vector = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
                matrix[ids] = torch.nn.functional.normalize(vector, p=2, dim=1).numpy()
        return matrix


def save_json(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--methods", nargs="+", choices=("bm25", "e5", "biomedical"),
                        default=["bm25", "e5", "biomedical"])
    args = parser.parse_args()
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    records, test_ids = load_dataset(args.data_dir)
    ids = manifest(records, test_ids)
    save_json(root / "sample_manifest.json", ids)

    length, rule = token_length_function(args.models_dir, False)
    passages = corpus(records, length, 200)
    with (root / "passage_sources.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["passage_id", "pmid", "passage_text_sha256"])
        for passage_id, pmid, text in passages:
            writer.writerow([passage_id, pmid, hashlib.sha256(text.encode()).hexdigest()])
    assert len(passages) == 2303
    question_ids = ids["retrieval_pmids"]
    questions = [records[q]["QUESTION"] for q in question_ids]
    result = {
        "n": len(question_ids), "label_counts": Counter(records[q]["final_decision"] for q in question_ids),
        "corpus_sources": len({p[1] for p in passages}), "passages": len(passages),
        "chunk_rule": rule, "methods": {},
    }
    save_json(root / "retrieval_summary.json", result)
    for method in args.methods:
        start = perf_counter()
        if method == "bm25":
            index = BM25(passages)
            scores = [index.score(q) for q in questions]
        else:
            encoder = Encoder(method, args.models_dir, args.threads)
            vectors = encoder.encode([p[2] for p in passages], "passage")
            scores = encoder.encode(questions, "query") @ vectors.T
            tmp = root / f"{method}.tmp.npy"
            np.save(tmp, vectors)
            tmp.replace(root / f"{method}_vectors.npy")
            del encoder, vectors
        result["methods"][method] = evaluate(method, question_ids, passages, scores, root)
        print(method, result["methods"][method], "seconds", round(perf_counter() - start, 2), flush=True)
        save_json(root / "retrieval_summary.json", result)


if __name__ == "__main__":
    main()
