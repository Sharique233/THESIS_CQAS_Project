# CQAS Chapter 4 run evidence

The completed study used published PubMedQA abstract contexts and a compact CPU model. The records preserve the exact question IDs, ranked passages, generated outputs, review judgements and computations behind each table.

| Chapter table | Supporting records |
|---|---|
| 4.1–4.3 | development_pilot/results/summary.json, top-ten rankings, and recorded run manifests |
| 4.4 | recorded/retrieval_summary.json, the three top-ten ranking CSVs and passage_relevance_review.csv |
| 4.5 | S0_answers.jsonl through S3_answers.jsonl and answer_relevance_review.csv |
| 4.6–4.7 | dialogue_manifest.json, dialogue_answers.jsonl and scored_dialogue_traces.json |
| 4.8 | Scored traces and review/dialogue_review.json with judgements for the requested quantities and citations |
| 4.9–4.10 | Response times, raw outputs, recorded passage IDs and queries in the dialogue logs |

## Scope and provenance

The retrieval comparison used 200 questions from the benchmark authors' designated test set. The single-turn response experiment used 40 of those questions, selected by label. The relevance audit used eight fixed questions. The dialogue experiment used 12 constructed dialogues, scored on two follow-ups per dialogue. The eligible source articles for those dialogues were outside the 200 single-turn question IDs. The review was AI-assisted. The use of a bfloat16 0.5B model and the reduced generation samples should be recorded as deviations from the original 7B plan.

The top-ten retrieval files identify each passage and its source PMID. The corpus mapping includes text checksums. The repository snapshot hashes and model revisions are pinned in the code and run manifests. Full abstract texts and model weights can be retrieved from their publishers by the evaluation scripts.

## Recalculate the reported tables from the saved outputs

From the extracted archive directory, run:

    python -m pip install numpy==2.5.5
    python code/score.py --results recorded --reviews review

The script writes summary_statistics.json, passage_relevance_review.csv and scored_dialogue_traces.json in recorded. The existing summary can also be opened directly.

## Reproduce the experiments

Use Python 3.12 and the versions listed below. The CPU run may take several minutes.

    python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install numpy==2.5.5 transformers==4.52.4 tokenizers==0.21.4
    python code/heldout.py --data-dir data --models-dir models --output-dir reproduced --threads 5
    python code/dialogues.py --data-dir data --models-dir models --output-dir reproduced
    python code/generate_cqas.py single --configs S0 S1 S2 --data-dir data --models-dir models --model-dir models/qwen --output-dir reproduced --threads 4 --batch-size 5
    python code/generate_cqas.py single --configs S3 --data-dir data --models-dir models --model-dir models/qwen --output-dir reproduced --threads 5 --batch-size 5
    python code/generate_cqas.py dialogue --data-dir data --models-dir models --model-dir models/qwen --output-dir reproduced --threads 3 --batch-size 1

The first two steps prepare the data and models, requiring internet access to the publishers. Inference timings vary with hardware and concurrent load. Recheck the review judgements before scoring any output that differs from the saved response or supplied passage trace. The two S3 executions in the original environment produced identical answer text on the registered question IDs. The first completed execution is retained.

Dataset citation. Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W., and Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research Question Answering. EMNLP-IJCNLP, 2567–2577. DOI 10.18653/v1/D19-1259.
