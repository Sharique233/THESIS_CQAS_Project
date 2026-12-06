"""Reproduce the CQAS PubMedQA development retrieval experiment."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import log1p
from pathlib import Path
import random
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np

SEED = 42
N_DEVELOPMENT = 100
K1 = 1.5
B = 0.75
DEPTHS = (1, 3, 5, 10)
WORD = re.compile(r"[^\W_]+", re.UNICODE)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
AUTHORS_REPO = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data"
DATA_HASHES = {
    "ori_pqal.json": "8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d",
    "test_ground_truth.json": "939fe566f09017d13b1ca64d2ddfee0bc2374b366048152997669cccedc44d51",
}
MODELS = {
    "e5": ("intfloat/e5-base-v2", "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"),
    "biomedical": ("pritamdeka/S-PubMedBert-MS-MARCO", "96786c7024f95c5aac7f2b9a18086c7b97b23036"),
}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def download(url, path, digest=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        urlretrieve(url, temporary)
        if digest and fingerprint(temporary) != digest:
            raise ValueError(f"Unexpected SHA-256 for {url}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_dataset(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    source = {}
    for filename, digest in DATA_HASHES.items():
        path = data_dir / filename
        if not path.exists():
            download(f"{AUTHORS_REPO}/{filename}", path, digest)
        if fingerprint(path) != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}. Obtain the original PubMedQA snapshot.")
        source[filename] = json.loads(path.read_text(encoding="utf-8"))
    records = source["ori_pqal.json"]
    test_ids = set(source["test_ground_truth.json"])
    if len(records) != 1000 or len(test_ids) != 500 or not test_ids <= records.keys():
        raise ValueError("Unexpected author-provided PubMedQA split.")
    for pmid, row in records.items():
        if (not pmid.isdecimal() or row["final_decision"] not in {"yes", "no", "maybe"}
                or not isinstance(row["QUESTION"], str) or not isinstance(row["LONG_ANSWER"], str)
                or not all(isinstance(row[key], list) and all(isinstance(x, str) for x in row[key])
                           for key in ("LABELS", "CONTEXTS"))
                or len(row["LABELS"]) != len(row["CONTEXTS"])):
            raise ValueError(f"Invalid PQA-L record: {pmid}")
    if any(label != records[pmid]["final_decision"]
           for pmid, label in source["test_ground_truth.json"].items()):
        raise ValueError("Official test labels do not match PQA-L decisions.")
    return records, test_ids


def development_sample(records, test_ids):
    groups = defaultdict(list)
    for pmid in sorted(records.keys() - test_ids, key=int):
        groups[records[pmid]["final_decision"]].append(pmid)
    sampler = random.Random(SEED)
    quotas = {"yes": 55, "no": 34, "maybe": 11}
    assert sum(quotas.values()) == N_DEVELOPMENT
    selected = [pmid for label, quota in quotas.items() for pmid in sampler.sample(groups[label], quota)]
    return sorted(selected, key=int)


def word_tokens(text):
    return WORD.findall(text.casefold())


def token_length_function(models_dir, word_chunks):
    if word_chunks:
        return lambda text: len(word_tokens(text)), "180 lexical tokens"
    from tokenizers import Tokenizer
    tokenizers = {}
    for name, (repo, revision) in MODELS.items():
        path = models_dir / name / "tokenizer.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            download(f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json", path)
        tokenizers[name] = Tokenizer.from_file(str(path))
    return lambda text: max(
        len(tokenizers["e5"].encode("passage: " + text).ids),
        len(tokenizers["biomedical"].encode(text).ids),
    ), "200 tokens measured with both embedding tokenizers"


def segment_source(record, length, limit):
    blocks = [
        " ".join(context.split()) for label, context in zip(record["LABELS"], record["CONTEXTS"], strict=True)
        if context.strip() and not label.upper().startswith("CONCLUSION")
    ]
    sentences = [s for block in blocks for s in SENTENCE_BOUNDARY.split(block)]
    parts = []
    for sentence in sentences:
        if length(sentence) <= limit:
            parts.append(sentence)
            continue
        fragment = []
        for word in sentence.split():
            if fragment and length(" ".join([*fragment, word])) > limit:
                parts.append(" ".join(fragment))
                fragment = []
            fragment.append(word)
        if fragment:
            parts.append(" ".join(fragment))
    chunk = []
    for part in parts:
        if chunk and length(" ".join([*chunk, part])) > limit:
            yield " ".join(chunk)
            last = chunk[-1]
            chunk = [last] if length(f"{last} {part}") <= limit else []
        chunk.append(part)
    if chunk:
        yield " ".join(chunk)


def corpus(records, length, limit):
    passages = []
    seen_by_source = set()
    for pmid in sorted(records, key=int):
        for n, passage in enumerate(segment_source(records[pmid], length, limit), 1):
            if (pmid, passage) in seen_by_source:
                continue
            if length(passage) > limit:
                raise ValueError(f"Passage exceeds the budget for {pmid}.")
            passages.append((f"{pmid}-{n:02d}", pmid, passage))
            seen_by_source.add((pmid, passage))
    return passages


class BM25:
    def __init__(self, passages):
        terms_by_passage = [Counter(word_tokens(text)) for _, _, text in passages]
        lengths = np.array([sum(terms.values()) for terms in terms_by_passage])
        normalizer = K1 * (1 - B + B * lengths / lengths.mean())
        posting_lists = defaultdict(list)
        for i, terms in enumerate(terms_by_passage):
            for term, frequency in terms.items():
                posting_lists[term].append((i, frequency))
        self.weights = {}
        self.size = len(passages)
        for term, entries in posting_lists.items():
            columns, frequencies = np.array(entries).T
            idf = log1p((self.size - len(entries) + 0.5) / (len(entries) + 0.5))
            self.weights[term] = (columns, idf * frequencies * (K1 + 1) / (frequencies + normalizer[columns]))

    def score(self, question):
        scores = np.zeros(self.size)
        for term in dict.fromkeys(word_tokens(question)):
            if term in self.weights:
                positions, weight = self.weights[term]
                scores[positions] += weight
        return scores


def encode_dense(name, models_dir, passages, questions):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(6)
    directory = models_dir / name
    if (directory / "config.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False, weights_only=True)
    else:
        repo, revision = MODELS[name]
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
        model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=False, weights_only=True)
    model.eval()
    if name == "e5":
        passages = ["passage: " + passage for passage in passages]
        questions = ["query: " + question for question in questions]

    @torch.inference_mode()
    def encode(texts):
        vectors = []
        for offset in range(0, len(texts), 12):
            batch = tokenizer(texts[offset:offset + 12], padding=True, truncation=True, max_length=512,
                              return_tensors="pt")
            mask = batch["attention_mask"].unsqueeze(-1)
            output = model(**batch).last_hidden_state
            means = (output * mask).sum(dim=1) / mask.sum(dim=1)
            vectors.append(torch.nn.functional.normalize(means, p=2, dim=1).numpy())
        return np.concatenate(vectors, axis=0)

    return encode(questions) @ encode(passages).T


def evaluate(method, query_ids, passages, scores_by_query, output_dir):
    hits = Counter()
    reciprocal_ranks = []
    case_rows = []
    trace_path = output_dir / f"{method}_top10.csv"
    with trace_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_pmid", "rank", "source_pmid", "passage_id", "score", "reference_source"])
        for pmid, scores in zip(query_ids, scores_by_query, strict=True):
            ranked = np.argsort(-scores, kind="stable")[:10]
            ranked = [idx for idx in ranked if method != "bm25" or scores[idx] > 0]
            source_rank = 0
            for rank, idx in enumerate(ranked, 1):
                passage_id, parent, _ = passages[idx]
                writer.writerow([pmid, rank, parent, passage_id, f"{scores[idx]:.12g}", int(parent == pmid)])
                if not source_rank and parent == pmid:
                    source_rank = rank
            for depth in DEPTHS:
                hits[depth] += int(0 < source_rank <= depth)
            reciprocal_ranks.append(1 / source_rank if source_rank else 0)
            case_rows.append({
                "query_pmid": pmid,
                "reference_rank_within_10": source_rank or None,
                "top_source_pmids": [passages[idx][1] for idx in ranked],
                "top_passage_ids": [passages[idx][0] for idx in ranked],
            })
    (output_dir / f"{method}_query_summary.json").write_text(json.dumps(case_rows, indent=2), encoding="utf-8")
    return {"n": len(query_ids), "hits": hits, "mrr_at_10": sum(reciprocal_ranks) / len(query_ids)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=("bm25", *MODELS), default=["bm25"])
    parser.add_argument("--word-chunks", action="store_true", help="Explicit BM25-only fallback requiring only NumPy.")
    args = parser.parse_args()
    if args.word_chunks and args.methods != ["bm25"]:
        parser.error("--word-chunks is restricted to the standalone BM25 pilot.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, test_ids = load_dataset(args.data_dir)
    selected = development_sample(records, test_ids)
    text_length, chunk_policy = token_length_function(args.models_dir, args.word_chunks)
    passages = corpus(records, text_length, 180 if args.word_chunks else 200)
    ids_by_passage = {pmid for _, pmid, _ in passages}
    if not set(selected) <= ids_by_passage:
        raise ValueError("Some development questions lack an indexed reference source.")
    (args.output_dir / "development_pmids.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
    with (args.output_dir / "passage_sources.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["passage_id", "pmid", "passage_text_sha256"])
        for passage_id, pmid, passage in passages:
            writer.writerow([passage_id, pmid, sha256(passage.encode()).hexdigest()])

    questions = [records[pmid]["QUESTION"] for pmid in selected]
    result = {
        "experiment": "PubMedQA PQA-L development retrieval pilot",
        "seed": SEED,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "label_counts": Counter(records[pmid]["final_decision"] for pmid in selected),
        "corpus_sources": len(ids_by_passage),
        "passages": len(passages),
        "chunk_policy": chunk_policy,
        "corpus_manifest_sha256": fingerprint(args.output_dir / "passage_sources.csv"),
        "input_sha256": DATA_HASHES,
        "model_revisions": {name: MODELS[name][1] for name in args.methods if name in MODELS},
        "results": {},
    }
    for method in args.methods:
        started = perf_counter()
        if method == "bm25":
            search = BM25(passages)
            scores = [search.score(question) for question in questions]
        else:
            scores = encode_dense(method, args.models_dir, [text for _, _, text in passages], questions)
        result["results"][method] = evaluate(method, selected, passages, scores, args.output_dir)
        print(method, result["results"][method], f"run seconds {perf_counter() - started:.2f}", flush=True)
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
