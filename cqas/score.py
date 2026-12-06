"""Aggregate saved retrieval, answer and assessed-dialogue records."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from .heldout import save_json

METHODS = ("bm25", "e5", "biomedical")
SINGLE = ("S0", "S1", "S2", "S3")
COMPARISON = ("C2", "C3")
CLASSES = ("yes", "no", "maybe")


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def f1s(pairs):
    result = {}
    for label in CLASSES:
        tp = sum(a == b == label for a, b in pairs)
        actual = sum(a == label for a, _ in pairs)
        predicted = sum(b == label for _, b in pairs)
        result[label] = 2 * tp / (actual + predicted) if actual + predicted else 0.0
    return result


def paired_bootstrap(deltas, num_turns):
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(deltas), size=(2000, len(deltas)))
    stats = np.asarray(deltas)[draws].sum(axis=1) / np.asarray(num_turns)[draws].sum(axis=1)
    return np.quantile(stats, [0.025, 0.975]).tolist()


def answer_results(root, ids, review):
    reference = set(ids["generation_pmids"])
    audit_ids = set(ids["review_pmids"])
    results, successes = {}, {}
    for cfg in SINGLE:
        rows = read_jsonl(root / f"{cfg}_answers.jsonl")
        assert {r["question_pmid"] for r in rows} == reference and len(rows) == len(reference)
        pairs = [(r["reference_label"], r["predicted_label"]) for r in rows]
        successes[cfg] = {r["question_pmid"]: int(r["reference_label"] == r["predicted_label"]) for r in rows}
        per_class = f1s(pairs)
        assert set(review[cfg]) <= audit_ids
        results[cfg] = {
            "attempted": len(rows), "correct": sum(successes[cfg].values()), "label_f1": per_class,
            "macro_f1": sum(per_class.values()) / len(CLASSES),
            "execution_failures": sum(r["execution_error"] is not None for r in rows),
            "unusable_label_outputs": sum(not r["format_valid"] for r in rows),
            "relevant": len(review[cfg]), "reviewed": len(audit_ids),
            "confusion": {label: Counter((p or "unusable") for g, p in pairs if g == label)
                          for label in CLASSES},
            "reference_source_in_prompt": sum(any(s.split("-")[0] == r["question_pmid"]
                                               for s in r["supplied_passage_ids"]) for r in rows),
        }
    sorted_ids = sorted(reference, key=int)
    paired = Counter(f'{successes["S0"][i]}{successes["S2"][i]}' for i in sorted_ids)
    effect = [successes["S2"][i] - successes["S0"][i] for i in sorted_ids]
    return results, {"both_success": paired["11"], "only_S0": paired["10"], "only_S2": paired["01"],
                     "neither": paired["00"], "difference": sum(effect) / len(effect),
                     "ci": paired_bootstrap(effect, [1] * len(effect))}


def retrieval_results(root, ids, judgements):
    assessed = judgements is not None
    judgements = judgements or {}
    if assessed:
        assert set(ids["review_pmids"]) == set(judgements)
    all_ids = set(ids["retrieval_pmids"])
    plotted = {}
    review_rows = []
    for name in METHODS:
        with (root / f"{name}_top10.csv").open(encoding="utf-8") as handle:
            data = list(csv.DictReader(handle))
        assert {r["query_pmid"] for r in data} <= all_ids
        rank = defaultdict(lambda: 11)
        relevant = 0
        for row in data:
            pmid = row["query_pmid"]
            r = int(row["rank"])
            if row["source_pmid"] == pmid:
                rank[pmid] = min(rank[pmid], r)
            if pmid in judgements and r <= 5:
                match = int(row["passage_id"] in judgements[pmid])
                relevant += match
                review_rows.append({"method": name, **row, "relevant": match})
        plotted[name] = {"n": len(all_ids),
                         "hits": {str(k): sum(rank[p] <= k for p in all_ids) for k in (1, 3, 5, 10)},
                         "mrr_at_10": sum(1 / rank[p] for p in all_ids if rank[p] <= 10) / len(all_ids),
                         "relevant": relevant if assessed else None,
                         "passages_judged": sum(r["method"] == name for r in review_rows) if assessed else None,
                         "judged_questions": len(judgements) if assessed else None}
    if review_rows:
        with (root / "passage_relevance_review.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(review_rows[0]))
            writer.writeheader()
            writer.writerows(review_rows)
    return plotted


def conversational_results(root, review):
    gold = {f"{r['dialogue_id']}.{r['turn']}": r
            for r in json.loads((root / "dialogue_manifest.json").read_text())}
    rows = read_jsonl(root / "dialogue_answers.jsonl")
    expected = {(cfg, turn_id) for cfg in COMPARISON for turn_id in gold}
    assert len(rows) == len(expected) == 48
    assert {(r["configuration"], r["turn_id"]) for r in rows} == expected
    assert set(review) == {f"{turn_id}:{cfg}" for cfg, turn_id in expected}
    by_config = {cfg: {} for cfg in COMPARISON}
    for row in rows:
        case = row["turn_id"]
        config = row["configuration"]
        judgement = review[f"{case}:{config}"]
        assert judgement.get("reviewed_output") == row["generated_answer"]
        assert judgement["success"] in (False, True)
        assert judgement["status"] in ("answer", "clarify", "insufficient", "unusable")
        assert judgement["claim_support"] in ("supported", "contradicted", "unestablished", "no_claim", "unassessable")
        assert isinstance(judgement["supporting_links"], list)
        by_config[config][case] = {**row, **gold[case], **judgement}

    result = {}
    cases = {}
    for cfg, entries in by_config.items():
        audit = [r for r in entries.values() if r["designated"]]
        labels = Counter(r["claim_support"] for r in audit)
        assessable = labels["supported"] + labels["contradicted"] + labels["unestablished"]
        answerable = [r for r in entries.values() if r["expected_status"] == "answer"]
        insuff = [r for r in entries.values() if r["expected_status"] == "insufficient"]
        clarify = [r for r in entries.values() if r["expected_status"] == "clarify"]
        valid_citations = sum(
            i in {p["prompt_id"] for p in r["supplied"]} for r in audit for i in r["citations"]
        )
        counts = Counter()
        for r in audit:
            counts["supporting_links"] += len(r["supporting_links"])
            if r["claim_support"] in ("supported", "contradicted", "unestablished"):
                counts["cited_claims"] += int(bool(r["supporting_links"]))
        per_category = defaultdict(lambda: {"success": 0, "n": 0})
        for row in audit:
            per_category[row["category"]]["n"] += 1
            per_category[row["category"]]["success"] += int(row["success"])
        seconds = [x["end_to_end_seconds"] for x in entries.values() if x["execution_error"] is None]
        result[cfg] = {
            "n": len(entries), "successes": sum(r["success"] for r in entries.values()),
            "evaluated_categories": per_category,
            "reviewed_designated": len(audit), "claim_labels": labels, "assessable": assessable,
            "valid_citations": valid_citations, "citations": sum(len(r["citations"]) for r in audit),
            "supporting_links": counts["supporting_links"],
            "reviewed_citation_links": sum(len(r["citations"]) for r in audit if r["claim_support"] != "no_claim"),
            "claims_with_supported_citation": counts["cited_claims"],
            "substantive": sum(r["status"] == "answer" for r in entries.values()),
            "answerable": len(answerable), "successful_answer": sum(r["success"] for r in answerable),
            "expected_insuff": len(insuff), "correct_insuff": sum(r["success"] for r in insuff),
            "expected_clarify": len(clarify), "correct_clarify": sum(r["success"] for r in clarify),
            "unnecessary_insuff": sum(r["status"] == "insufficient" for r in answerable),
            "runtime_failure": sum(r["execution_error"] is not None for r in entries.values()),
            "rewrites_fallback": sum(r["fallback"] for r in entries.values()),
            "status_format_valid": sum(r["response_status"] is not None for r in entries.values()),
            "timed_n": len(seconds), "median_s": float(np.median(seconds)), "p95_s": float(np.quantile(seconds, .95)),
        }
        cases[cfg] = entries

    improvements = Counter()
    by_dialogue = defaultdict(list)
    for turn_id, row in gold.items():
        a, b = (int(cases[cfg][turn_id]["success"]) for cfg in COMPARISON)
        improvements[f"{a}{b}"] += 1
        by_dialogue[row["dialogue_id"]].append(b - a)
    deltas = [sum(xs) for xs in by_dialogue.values()]
    group_sizes = [len(xs) for xs in by_dialogue.values()]
    return result, {"both_success": improvements["11"], "C3_only": improvements["01"],
                    "C2_only": improvements["10"], "neither": improvements["00"],
                    "paired_turns": len(gold), "dialogues": len(by_dialogue),
                    "difference": sum(deltas) / len(gold), "ci": paired_bootstrap(deltas, group_sizes)}, cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--reviews", type=Path, required=True)
    args = p.parse_args()
    root = args.results
    reviews = args.reviews

    def load(folder, name):
        return json.loads((folder / f"{name}.json").read_text())

    ids = load(root, "sample_manifest")
    retrieval = retrieval_results(root, ids, load(reviews, "passage_relevance"))
    single, single_pair = answer_results(root, ids, load(reviews, "answer_relevance"))
    dialogue, dialogue_pair, case_traces = conversational_results(root, load(reviews, "dialogue_review"))
    save_json(root / "summary_statistics.json", {"retrieval": retrieval, "single": single,
              "single_pair": single_pair, "dialogue": dialogue, "dialogue_pair": dialogue_pair})
    save_json(root / "scored_dialogue_traces.json", case_traces)


if __name__ == "__main__":
    main()
