# CQAS Research Console

Local implementation of the MSc thesis *An Intelligent Contextual Healthcare Question Answering System (CQAS) Using Retrieval-Augmented Generation (RAG), Large Language Models (LLM) and Deep Learning*. It answers questions about the methods and findings of published studies. It is not a personal medical advice tool.

## Source package

This folder contains application source, dependency manifests, tests, and the archived thesis evidence. Python and Node dependencies, PubMedQA downloads, model weights, generated indexes, and new runs are not bundled; the commands below recreate them locally. For a first demo with BM25 passage search and saved comparisons, skip the PyTorch install and the `index` command. Run `prepare` for live passage search; saved results are already bundled. Install PyTorch and build the dense indexes for the full live models and experiments.

## Windows setup (PowerShell)

Install Python 3.12 and Node.js 22 LTS, then open PowerShell in the project directory. No PowerShell activation or execution-policy change is needed.

```powershell
# Run in PowerShell from the root of this extracted project.
py -3.12 -m venv .venv
$CqasPython = '.\.venv\Scripts\python.exe'
& $CqasPython -m pip install -r requirements.txt
& $CqasPython -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
$env:HF_HOME = "$PWD\models\hf"
$env:HF_HUB_DOWNLOAD_TIMEOUT = '90'
& $CqasPython -m cqas prepare
& $CqasPython -m cqas index
& $CqasPython -m uvicorn cqas.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. For frontend development, leave the API running and use `npm.cmd --prefix frontend run dev` in a second terminal; open http://127.0.0.1:5173. Restart the API after preparing a different corpus or building the frontend for the first time.

The first index build fetches encoder weights and can take several minutes on CPU. The first answer downloads and loads Qwen if uncached. The pinned weights come from Hugging Face; if a large transfer times out, rerun the same command with network access to Hugging Face and its CDN. Cached files are reused. If weights are unavailable, skip `index`: corpus preparation uses only tokenizer JSONs, and BM25 passage search, saved comparisons, and the experiments archive still work.

## Quick demo

1. **Ask CQAS** → **Reading comprehension study** → **Search passages only**. Inspect P1, PMID 17910536, and the excerpt stating 38 adults. This is live BM25 retrieval, not a generated answer.
2. **Compare C2 / C3** → select **D01.2** → **Open saved pair**. Show the fixed history, original and rewritten search queries, evidence, raw answers, and assessed support. Use **Run live comparison** to generate a separate new pair when E5 and Qwen are available.
3. **Experiments** → **saved thesis · thesis**. Show the held-out Hit@5 chart, expand the single-turn and dialogue metrics, select a trace, and export JSON or CSV.

Saved thesis cases are constructed dialogues from the frozen evaluation, not patient transcripts or new live results. Fixture data used by unit tests are synthetic and are not presented as experiment results.

## Reproduce and verify

In a new PowerShell terminal in the workspace:

```powershell
$CqasPython = '.\.venv\Scripts\python.exe'
$env:HF_HOME = "$PWD\models\hf"
$env:HF_HUB_DOWNLOAD_TIMEOUT = '90'
& $CqasPython -m unittest discover -s tests -v
& $CqasPython -m cqas prepare
& $CqasPython -m cqas score
& $CqasPython -m cqas retrieval --methods bm25
& $CqasPython -m cqas index
& $CqasPython -m cqas smoke
& $CqasPython -m cqas retrieval
& $CqasPython -m cqas single
& $CqasPython -m cqas dialogue
```

`score` recalculates the saved chapter results independently of inference. It accepts `--manifests <recorded folder> --reviews <review folder>` in the archive format. The input archive is preserved in `evidence/`; scores and fresh runs go to distinct timestamped directories in `runs/`. Fresh sampling uses the supplied frozen files, not a new draw. The retrieval command writes dev and held-out ranks, source-recovery counts at 1/3/5/10, MRR@10, and held-out passage relevance where available. Passage relevance is an audit of the returned passages for the eight reviewed questions, not a source-recovery score.

The single-turn stage runs S0–S3 on the same 40 registered questions and reports accuracy, macro-F1 and confusion. Fresh dialogue uses the 24 scripted follow-ups (alternating condition order), reports annotated passage availability and output-derived measures, and marks task success and claim support unavailable without corresponding review. Do not transfer archived judgements to different model text or evidence. The saved scorer validates reviewed dialogue text and computes the historical paired effect with 2,000 whole-dialogue resamples at seed 42. It preserves the designated audit denominators separately from the 24-turn totals.

### Reproducibility notes

- The two public PubMedQA files are SHA-256 checked against the archived hashes. The index uses only context blocks; conclusion labels are filtered before heuristic sentence segmentation with last-segment overlap. The maximum across both tokenizers (including E5 passage prefix) is 200 tokens. Passage IDs retain the archived source ordinal before within-source deduplication.
- The rebuilt corpus matched all 2,303 archive rows (passage ID, parent PMID and text SHA-256) from 1,000 articles. Test decision labels, long answers, and dialogue/relevance annotations are never passed into prompts. Parent PMID recovery is not claim support.
- Runtime reuses the archived BM25 and encoder implementations and prompt text. Dense embeddings use attention-mask pooling, normalization, exact cosine scores, and stable corpus-order tie breaking. Cached matrices include the corpus fingerprint and pinned revision in their filename. Logs include the actual query, rewrite, IDs, text, scores, citation resolution and timings. The old dialogue logs do not contain similarity scores; the interface leaves them unavailable.
- The shared runtime runs fresh generation one question at a time; the archive used batches of five for single-turn experiments. The archived reproduction scripts retain that option. Greedy CPU Qwen uses bfloat16, 48 answer tokens, 40 rewrite tokens, and the 8,192-token chat-template guard. Absolute latency depends on CPU, batch size and warmup; live end-to-end time may include model loading.
- The system uses public biomedical abstracts and constructed evaluation histories only. Live prompts and answers are written locally to the run directory. Do not enter private patient data.

## Layout

- `cqas/engine.py` — shared retrieval, generation, ranking, and trace runtime.
- `cqas/api.py` — typed FastAPI endpoints; API schema at http://127.0.0.1:8000/docs.
- `cqas/__main__.py` and `cqas/score.py` — corpus, index, evaluation and saved scoring CLI.
- `frontend/src/main.tsx` — Ask, Compare, and Experiments views.
- `tests/test_pipeline.py` — CPU-light tests without model weights.
- `evidence/` — original chapter scripts, registered inputs, review judgements, and outputs.
