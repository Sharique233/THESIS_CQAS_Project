# CQAS development retrieval pilot

This archive records the retrieval evaluation run to support the CQAS thesis draft. It covers 100 PubMedQA development questions and all three retrieval approaches. The model code and data are downloaded from the publishers when needed. The run contains no generated healthcare answers or held-out evaluation results.

## Files

- run_retrieval_pilot.py reproduces the dataset split, passage segmentation, retrieval and scoring.
- results/summary.json contains the corpus counts and aggregate scores.
- results/development_pmids.txt is the list of question IDs.
- results/passage_sources.csv maps passage IDs to source PMIDs and preserves passage text checksums.
- results/*_top10.csv contains every query’s first ten retrieved passage IDs, source PMIDs and scores.
- results/*_query_summary.json records the first reference-source rank for each query.

## Reproduce the run

Create and activate a Python 3.12 virtual environment. Install the CPU version of PyTorch and the other versions used in the pilot.

    python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install numpy==2.5.5 transformers==4.52.4 tokenizers==0.21.4
    python run_retrieval_pilot.py --output-dir rerun --methods bm25 e5 biomedical

The script verifies the two author-supplied PubMedQA files by SHA-256 and loads the encoders by pinned model revisions. It downloads encoder weights on the first run. The dense calculations may take several minutes on a CPU. Compare rerun/summary.json with results/summary.json and retain the rankings and environment record with the thesis evidence. Floating-point scores can vary with the inference environment.

## Study provenance

The pilot was performed with coding assistance for the CQAS working draft. Record who ran and checked the experiment and any assistance required by your programme. Cite Jin et al. (2019), PubMedQA: A Dataset for Biomedical Research Question Answering, doi:10.18653/v1/D19-1259. Data snapshots and model revisions are recorded in the script and summary. The official dataset and model weights are retrieved from their publishers and remain subject to their terms.
