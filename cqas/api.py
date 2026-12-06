import csv
import io
from typing import Literal
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .engine import DATA, RECORDED, ROOT, RUNS, Engine, read, recorded_traces, save_json
from .__main__ import add_dialogue_measures, new_run
from .score import read_jsonl

app = FastAPI(title="CQAS Research Console")
engine = Engine()


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    history: list[Message] = Field(default_factory=list, max_length=24)

    @field_validator("question")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Enter a study question.")
        return value.strip()


class Ask(Question):
    configuration: Literal["C2", "C3", "S0", "S1", "S2", "S3"] = "S1"


class Passage(BaseModel):
    prompt_id: str
    passage_id: str
    source_pmid: str
    text: str | None = None
    score: float | None = None
    rank: int
    url: str


class Citation(BaseModel):
    id: str
    passage_id: str | None
    pmid: str | None


class DialogueCase(Question):
    dialogue_id: str
    turn: int
    category: str


class Trace(BaseModel):
    model_config = {"extra": "allow"}
    configuration: str
    origin: str
    question: str
    history: list[Message] = Field(default_factory=list)
    query: str | None = None
    raw_rewrite: str | None = None
    fallback: bool = False
    supplied: list[Passage]
    generated_answer: str
    response_status: str | None = None
    predicted_label: str | None = None
    citation_mapping: list[Citation]
    execution_error: str | None = None
    end_to_end_seconds: float | None = None


@app.get("/api/status")
def status():
    file = DATA / "corpus.json"
    return {"corpus": read(file)["manifest"] if file.exists() else None}


@app.post("/api/search", response_model=list[Passage])
def search(request: Question):
    try:
        return engine.search(request.question)
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc


def live(rows):
    root = new_run("live")
    save_json(root / "traces.json", rows)
    save_json(root / "metadata.json", {"origin": "live"})
    save_json(root / "summary.json", {"traces": len(rows),
              "completed": sum(r["execution_error"] is None for r in rows)})
    return rows


@app.post("/api/ask", response_model=Trace)
def ask(request: Ask):
    return live([engine.run(request.configuration, request.question,
                            [m.model_dump() for m in request.history])])[0]


@app.post("/api/compare", response_model=list[Trace])
def compare(request: Question):
    history = [m.model_dump() for m in request.history]
    return live([engine.run(c, request.question, history) for c in ("C2", "C3")])


@app.get("/api/cases", response_model=list[DialogueCase])
def cases():
    return read(RECORDED / "dialogue_manifest.json")


@app.get("/api/cases/{turn_id}", response_model=list[Trace])
def saved_case(turn_id: str):
    inputs = {f"{row['dialogue_id']}.{row['turn']}": DialogueCase.model_validate(row).model_dump()
              for row in cases()}
    rows = [r for r in read_jsonl(RECORDED / "dialogue_answers.jsonl") if r["turn_id"] == turn_id]
    if not rows:
        raise HTTPException(404, "Unknown thesis case")
    reviews = read(RECORDED.parent / "review" / "dialogue_review.json")
    for row in rows:
        row["claim_support"] = reviews[f"{turn_id}:{row['configuration']}"]["claim_support"]
    return sorted(recorded_traces(rows, inputs), key=lambda r: r["configuration"])


@app.get("/api/runs")
def runs():
    archived = read(RECORDED / "summary_statistics.json")
    archived["development"] = read(RECORDED.parent / "development_pilot/results/summary.json")["results"]
    rows = read_jsonl(RECORDED / "dialogue_answers.jsonl")
    for row in rows:
        row["supplied_passage_ids"] = [p["passage_id"] for p in row["supplied"]]
    add_dialogue_measures(archived["dialogue"], rows, cases())
    for record in archived["single"].values():
        record["accuracy"] = record["correct"] / record["attempted"]
    output = [dict(id="thesis", origin="saved thesis", summary=archived)]
    for path in sorted(RUNS.glob("*/summary.json"), reverse=True):
        output.append(dict(id=path.parent.name, summary=read(path), **read(path.parent / "metadata.json")))
    return output


def run_rows(key):
    if key == "thesis":
        gold = {f"{row['dialogue_id']}.{row['turn']}": row for row in cases()}
        rows = read_jsonl(RECORDED / "dialogue_answers.jsonl")
        reviews = read(RECORDED.parent / "review" / "dialogue_review.json")
        for row in rows:
            review = reviews[f"{row['turn_id']}:{row['configuration']}"]
            row.update(claim_support=review["claim_support"], task_success=review["success"],
                       supporting_links=review["supporting_links"])
        rows = recorded_traces(rows, gold)
        return rows + recorded_traces([r for c in range(4)
                                      for r in read_jsonl(RECORDED / f"S{c}_answers.jsonl")])
    if not key or Path(key).name != key or key in (".", ".."):
        raise HTTPException(404, "Unknown run")
    root = RUNS / key
    if not (root / "summary.json").is_file():
        raise HTTPException(404, "Unknown run")
    if (root / "traces.json").exists():
        return read(root / "traces.json")
    rows = [r for file in sorted(root.glob("*answers.jsonl")) for r in read_jsonl(file)]
    if rows:
        return rows
    return [{"split": file.parent.name, "method": file.stem.removesuffix("_top10"), **r}
            for file in sorted(root.glob("*/*_top10.csv"))
            for r in csv.DictReader(file.read_text(encoding="utf-8").splitlines())]


@app.get("/api/runs/{key}/traces")
def traces(key: str):
    return run_rows(key)


@app.get("/api/runs/{key}/export")
def export(key: str, format: Literal["json", "csv"] = "json"):
    import json
    rows = run_rows(key)
    summary = next(r["summary"] for r in runs() if r["id"] == key)
    if format == "json":
        content = json.dumps({"summary": summary, "traces": rows}, ensure_ascii=False)
        mime = "application/json"
    else:
        buffer = io.StringIO()
        fields = sorted({k for row in rows for k in row})
        writer = csv.DictWriter(buffer, fieldnames=fields or ["summary"])
        writer.writeheader()
        for row in rows or [{"summary": summary}]:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
        content, mime = buffer.getvalue(), "text/csv"
    return Response(content, media_type=mime,
                    headers={"Content-Disposition": f'attachment; filename="cqas-{key}.{format}"'})


if (ROOT / "frontend/dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True), name="frontend")
