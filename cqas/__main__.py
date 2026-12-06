import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from .engine import DATA, MODELS_DIR, RECORDED, RUNS, Engine, read, save_json
from .run_retrieval_pilot import MODELS, corpus, evaluate, load_dataset, token_length_function
from .score import answer_results, conversational_results, read_jsonl, retrieval_results


def new_run(stage):
    path = RUNS / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{stage}-{uuid4().hex[:8]}"
    path.mkdir(parents=True)
    return path


def prepare():
    records, _ = load_dataset(DATA)
    length, rule = token_length_function(MODELS_DIR, False)
    passages = corpus(records, length, 200)
    with (RECORDED / "passage_sources.csv").open(encoding="utf-8") as stream:
        archived = list(csv.DictReader(stream))
    computed = [(pid, pmid, hashlib.sha256(body.encode()).hexdigest()) for pid, pmid, body in passages]
    expected = [(p["passage_id"], p["pmid"], p["passage_text_sha256"]) for p in archived]
    report = dict(sources=len({p[1] for p in passages}), passages=len(passages),
                  historical_passages=len(expected), exact_manifest_match=computed == expected,
                  rows_only_in_rebuild=len(set(computed) - set(expected)), policy=rule)
    save_json(DATA / "corpus.json", {"manifest": report, "passages": passages})
    print(report)


def review_path():
    return RECORDED.parent / "review"


def support_availability(rows, gold):
    lookup = {f"{r['dialogue_id']}.{r['turn']}": r for r in gold}
    counts = defaultdict(lambda: dict(available=0, annotated=0))
    for row in rows:
        ids = lookup[row["turn_id"]]["gold_passage_ids"]
        result = counts[row["configuration"]]
        result["annotated"] += bool(ids)
        result["available"] += bool(set(ids) & set(row["supplied_passage_ids"]))
    return dict(counts)


def add_dialogue_measures(summary, rows, gold):
    availability = support_availability(rows, gold)
    for config, measures in summary.items():
        group = [row for row in rows if row["configuration"] == config]
        latency = [row["end_to_end_seconds"] for row in group if not row["execution_error"]]
        measures.update(citation_turns=sum(bool(row["citations"]) for row in group),
                        clarification=sum(row["response_status"] == "clarify" for row in group),
                        insufficient=sum(row["response_status"] == "insufficient" for row in group),
                        citation_ids=sum(len(row["citations"]) for row in group),
                        valid_citation_ids=sum(
                            cite in {p["prompt_id"] for p in row["supplied"]}
                            for row in group for cite in row["citations"]),
                        timed_n=len(latency), median_s=float(np.median(latency)) if latency else None,
                        p95_s=float(np.quantile(latency, .95)) if latency else None,
                        support_availability=availability[config])


def score_saved(source, reviews):
    root = new_run("saved-score")
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, root / path.name)
    summary = {}
    sample = root / "sample_manifest.json"
    audited = source == RECORDED or reviews.resolve() != review_path()
    if (root / "retrieval_summary.json").exists():
        relevance = reviews / "passage_relevance.json"
        judgement = read(relevance) if audited and relevance.exists() else None
        summary["retrieval"] = retrieval_results(root, read(sample), judgement)
    if all((root / f"S{i}_answers.jsonl").exists() for i in range(4)):
        review = reviews / "answer_relevance.json"
        assessed = audited and review.exists()
        judgement = read(review) if assessed else {f"S{i}": [] for i in range(4)}
        single, summary["single_pair"] = answer_results(root, read(sample), judgement)
        for record in single.values():
            record["accuracy"] = record["correct"] / record["attempted"]
            if not assessed:
                record.update(relevant=None, reviewed=None)
        summary["single"] = single
    if (root / "dialogue_answers.jsonl").exists():
        rows = read_jsonl(root / "dialogue_answers.jsonl")
        for row in rows:
            row["supplied_passage_ids"] = [p["passage_id"] for p in row["supplied"]]
        gold = read(root / "dialogue_manifest.json")
        review = reviews / "dialogue_review.json"
        if audited and review.exists():
            dialogue, summary["dialogue_pair"], traces = conversational_results(root, read(review))
            save_json(root / "scored_dialogue_traces.json", traces)
        else:
            dialogue = {cfg: dict(n=len(gold), successes=None, claim_support=None) for cfg in ("C2", "C3")}
            summary["dialogue_pair"] = None
        add_dialogue_measures(dialogue, rows, gold)
        summary["dialogue"] = dialogue
    if not summary:
        raise ValueError("No supported saved generation or audited retrieval logs were found.")
    save_json(root / "metadata.json", {"origin": "saved thesis" if source == RECORDED else "imported evidence"})
    save_json(root / "summary.json", summary)
    print(root)


def benchmark(args):
    engine = Engine()
    root = new_run(args.stage)
    ids = read(args.manifests / "sample_manifest.json")
    shutil.copy2(args.manifests / "sample_manifest.json", root)
    summary = {}
    if args.stage == "retrieval":
        records, _ = load_dataset(DATA)
        development = args.manifests.parent / "development_pilot/results/development_pmids.txt"
        for split, selected in [("development", development.read_text().split()), ("held_out", ids["retrieval_pmids"])]:
            folder = root / split
            folder.mkdir()
            questions = [records[key]["QUESTION"] for key in selected]
            summary[split] = {m: evaluate(m, selected, engine.passages, engine.scores(m, questions), folder)
                              for m in args.methods}
            if split == "held_out":
                judgements = read(args.reviews / "passage_relevance.json")
                for method, measures in summary[split].items():
                    with (folder / f"{method}_top10.csv").open(encoding="utf-8") as stream:
                        audited = [r for r in csv.DictReader(stream) if r["query_pmid"] in judgements and int(r["rank"]) <= 5]
                    measures.update(relevant=sum(r["passage_id"] in judgements[r["query_pmid"]] for r in audited),
                                    passages_judged=len(audited))
    elif args.stage == "single":
        records, _ = load_dataset(DATA)
        for config in ("S0", "S1", "S2", "S3"):
            with (root / f"{config}_answers.jsonl").open("w", encoding="utf-8") as handle:
                for pmid in ids["generation_pmids"]:
                    item = records[pmid]
                    row = engine.run(config, item["QUESTION"], [])
                    row.update(question_pmid=pmid, reference_label=item["final_decision"])
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
        summary, pair = answer_results(root, ids, {c: [] for c in ("S0", "S1", "S2", "S3")})
        for record in summary.values():
            record.update(relevant=None, reviewed=None)
            record["accuracy"] = record["correct"] / record["attempted"]
        summary = dict(single=summary, single_pair=pair)
    else:
        gold = read(args.manifests / "dialogue_manifest.json")
        shutil.copy2(args.manifests / "dialogue_manifest.json", root)
        rows = []
        with (root / "dialogue_answers.jsonl").open("w", encoding="utf-8") as handle:
            for index, case in enumerate(gold):
                for cfg in (("C2", "C3") if index % 2 == 0 else ("C3", "C2")):
                    row = engine.run(cfg, case["question"], case["history"])
                    row.update(dialogue_id=case["dialogue_id"], turn=case["turn"],
                               turn_id=f"{case['dialogue_id']}.{case['turn']}")
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
        results = {c: dict(n=len(gold), task_success=None, claim_support=None,
                           errors=sum(bool(r["execution_error"]) for r in rows if r["configuration"] == c))
                   for c in ("C2", "C3")}
        add_dialogue_measures(results, rows, gold)
        summary = dict(dialogue=results, dialogue_pair=None)
    save_json(root / "metadata.json", {"origin": "live"})
    save_json(root / "summary.json", summary)
    print(root)


def main():
    parser = argparse.ArgumentParser(description="CQAS study reproduction")
    parser.add_argument("stage", choices=["prepare", "index", "retrieval", "single", "dialogue", "score", "smoke"])
    parser.add_argument("--methods", nargs="+", choices=["bm25", *MODELS], default=["bm25", *MODELS])
    parser.add_argument("--manifests", type=Path, default=RECORDED)
    parser.add_argument("--reviews", type=Path, default=review_path())
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "index":
        engine = Engine()
        for method in args.methods:
            if method == "bm25":
                print("BM25", engine.bm25.size)
            else:
                print(method, engine.dense(method, build=True)[1].shape, flush=True)
    elif args.stage == "score":
        score_saved(args.manifests.resolve(), args.reviews)
    elif args.stage == "smoke":
        result = Engine().run("S1", "Did strategy instruction improve reading comprehension in adults with mild intellectual disabilities?", [])
        print(json.dumps(result, indent=2))
        if result["execution_error"]:
            parser.exit(1)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
