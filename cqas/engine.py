from pathlib import Path
import csv
import os
import json
import re
from functools import cached_property
from hashlib import sha256
from tempfile import NamedTemporaryFile
from threading import RLock
from time import perf_counter

import numpy as np

from .heldout import Encoder, save_json
from .run_retrieval_pilot import BM25, MODELS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS_DIR = ROOT / "models"
RECORDED = ROOT / "evidence" / "recorded"
RUNS = ROOT / "runs"
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
METHODS = {"S0": None, "S1": "bm25", "S2": "e5", "S3": "biomedical",
           "C2": "e5", "C3": "e5"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rank(scores, depth, positive=False):
    return [int(i) for i in np.argsort(-scores, kind="stable")[:depth]
            if not positive or scores[i] > 0]


def citations(raw, passages):
    lookup = {p["prompt_id"]: p for p in passages}
    return [{"id": label, "passage_id": lookup.get(label, {}).get("passage_id"),
             "pmid": lookup.get(label, {}).get("source_pmid")}
            for label in re.findall(r"\bP\d+\b", raw)]


def answer_messages(instruction, question, history, passages, use_evidence=True):
    content = "Question: " + question
    if use_evidence:
        content += "\n\nAbstract passages:\n" + "\n\n".join(
            f"[{p['prompt_id']}] {p['text']}" for p in passages)
    return [{"role": "system", "content": instruction}, *history,
            {"role": "user", "content": content}]


class Engine:
    def __init__(self):
        self.lock = RLock()
        self.encoders = {}
        self.vectors = {}

    @cached_property
    def corpus_snapshot(self):
        path = DATA / "corpus.json"
        if not path.exists():
            raise ValueError("No corpus is prepared. Run python -m cqas prepare first.")
        payload = path.read_bytes()
        return json.loads(payload), sha256(payload).hexdigest()

    @property
    def passages(self):
        return self.corpus_snapshot[0]["passages"]

    @cached_property
    def bm25(self):
        return BM25(self.passages)

    @cached_property
    def generator(self):
        from .generate_cqas import Generator
        return Generator(MODELS_DIR / "qwen", 4)

    def dense(self, method, build=False):
        key = self.corpus_snapshot[1]
        path = DATA / f"{method}-{MODELS[method][1]}-{key}.npy"
        if not path.exists() and not build:
            raise ValueError(f"No {method} index for this corpus. Run python -m cqas index.")
        if method not in self.encoders:
            self.encoders[method] = Encoder(method, MODELS_DIR / "hf", 4)
        encoder = self.encoders[method]
        if method not in self.vectors:
            if not path.exists():
                vectors = encoder.encode([p[2] for p in self.passages], "passage")
                with NamedTemporaryFile(dir=DATA, suffix=".npy", delete=False) as stream:
                    tmp = Path(stream.name)
                    np.save(stream, vectors)
                try:
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
            self.vectors[method] = np.load(path, allow_pickle=False)
        return encoder, self.vectors[method]

    def scores(self, method, queries):
        if method == "bm25":
            return [self.bm25.score(q) for q in queries]
        encoder, index = self.dense(method)
        return encoder.encode(queries, "query") @ index.T

    def search(self, question, method="bm25", depth=5):
        with self.lock:
            scores = self.scores(method, [question])[0]
            results = []
            for position, i in enumerate(rank(scores, depth, method == "bm25"), 1):
                passage_id, source, passage = self.passages[i]
                results.append(dict(prompt_id=f"P{position}", rank=position,
                                    passage_id=passage_id, source_pmid=source, text=passage,
                                    score=float(scores[i]), url=f"https://pubmed.ncbi.nlm.nih.gov/{source}/"))
            return results

    def run(self, config, question, history):
        with self.lock:
            return self._run(config, question, history)

    def _run(self, config, question, history):
        from .prompts import (ANSWER_LIMIT, DIALOGUE, GUIDANCE, LABEL_RE, MODEL_ID,
                              MODEL_REVISION, SINGLE, STATUS_RE, rewrite_question)
        start = perf_counter()
        method = METHODS[config]
        dialogue = config in ("C2", "C3")
        query, rewrite, rewrite_s, fallback = question, None, 0, False
        raw, error, passages = "", None, []
        retrieval_s = generation_s = None
        try:
            if config == "C3":
                query, rewrite, rewrite_s, fallback = rewrite_question(
                    self.generator, dict(question=question, history=history))
            if method:
                before = perf_counter()
                passages = self.search(query, method)
                retrieval_s = perf_counter() - before
            instruction = DIALOGUE if dialogue else SINGLE + " " + GUIDANCE[bool(method)]
            messages = answer_messages(instruction, question, history, passages, bool(method))
            [raw], generation_s = self.generator.run([messages], ANSWER_LIMIT)
        except Exception as exc:
            error = str(exc)
        match = (STATUS_RE if dialogue else LABEL_RE).match(raw)
        resolved = citations(raw, passages)
        return dict(configuration=config, question=question, history=history,
                    query=query if method else None, raw_rewrite=rewrite, fallback=fallback,
                    supplied=passages, supplied_passage_ids=[p["passage_id"] for p in passages],
                    generated_answer=raw, response_status=match[1].lower() if match and dialogue else None,
                    predicted_label=match[1].lower() if match and not dialogue else None,
                    format_valid=bool(match), citations=[c["id"] for c in resolved], citation_mapping=resolved,
                    claim_support=None, execution_error=error, rewrite_seconds=rewrite_s,
                    retrieval_seconds=retrieval_s, generation_seconds=generation_s,
                    end_to_end_seconds=perf_counter() - start, origin="live",
                    model=dict(id=MODEL_ID, revision=MODEL_REVISION, device="cpu", dtype="bfloat16"),
                    retriever=dict(method=method, revision=MODELS.get(method, (None, None))[1]))


def recorded_traces(rows, gold=None):
    passages = {}
    if (DATA / "corpus.json").exists():
        corpus = read(DATA / "corpus.json")
        if corpus["manifest"]["exact_manifest_match"]:
            passages = {key: body for key, _, body in corpus["passages"]}
    ranks = {}
    for method in ("bm25", "e5", "biomedical"):
        with (RECORDED / f"{method}_top10.csv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                ranks[method, row["query_pmid"], row["passage_id"]] = float(row["score"])
    for row in rows:
        if gold is not None:
            row.update(gold[row["turn_id"]])
        supplied = row.get("supplied", [])
        if "supplied" not in row:
            supplied = [dict(prompt_id=f"P{i}", passage_id=pid, source_pmid=pid.split("-")[0])
                        for i, pid in enumerate(row["supplied_passage_ids"], 1)]
        for i, p in enumerate(supplied, 1):
            pid = p["passage_id"]
            p.update(rank=i, text=passages.get(pid), url=f"https://pubmed.ncbi.nlm.nih.gov/{p['source_pmid']}/")
            p["score"] = ranks.get((METHODS[row["configuration"]], row.get("question_pmid"), pid))
        row.update(origin="saved thesis", supplied=supplied,
                   citation_mapping=citations(row["generated_answer"], supplied))
    return rows
