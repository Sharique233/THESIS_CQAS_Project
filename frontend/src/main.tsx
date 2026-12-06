import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Message = { role: "user" | "assistant"; content: string };
type Passage = {
  prompt_id: string;
  passage_id: string;
  source_pmid: string;
  text?: string;
  score?: number;
  rank: number;
  url: string;
};
type Citation = { id: string; passage_id: string | null; pmid: string | null };
type Trace = {
  configuration: string;
  origin: string;
  question: string;
  query?: string;
  raw_rewrite?: string;
  fallback?: boolean;
  supplied: Passage[];
  generated_answer: string;
  response_status?: string;
  predicted_label?: string;
  citation_mapping: Citation[];
  claim_support?: string;
  execution_error?: string;
  end_to_end_seconds?: number;
};
type Case = {
  dialogue_id: string;
  turn: number;
  question: string;
  category: string;
  history: Message[];
};
type Run = { id: string; origin: string; summary: Record<string, unknown> };
const examples = [
  "How many adults with mild intellectual disabilities took part in the reading comprehension programme?",
  "In the small saphenous vein study, how many patients received below-mid-calf access?",
  "Does weekend hospital care affect patient outcomes?",
];
const views = ["Ask CQAS", "Compare C2 / C3", "Experiments"] as const;
const modes = {
  S1: "BM25 + Qwen",
  C2: "Direct · E5",
  C3: "Contextual · rewrite + E5",
  S2: "E5 + Qwen",
  S3: "Biomedical + Qwen",
  S0: "Qwen only",
};
const names: Record<string, string> = {
  C2: "C2 · Direct",
  C3: "C3 · Rewrite",
  S0: "S0 · Qwen only",
  S1: "S1 · BM25",
  S2: "S2 · E5",
  S3: "S3 · Biomedical",
};

async function api<T>(path: string, data?: unknown): Promise<T> {
  const response = await fetch(
    "/api/" + path,
    data === undefined
      ? undefined
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        },
  );
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : "The request could not be completed.",
    );
  }
  return response.json();
}

function Evidence({
  passages,
  citations = [],
}: {
  passages: Passage[];
  citations?: Citation[];
}) {
  if (!passages.length) return <p className="muted">No passages returned.</p>;
  return (
    <div className="evidence">
      {passages.map((p) => (
        <article key={p.prompt_id} className="passage">
          <div className="meta">
            <strong>{p.prompt_id}</strong>
            <span>Rank {p.rank}</span>
            <a href={p.url} target="_blank" rel="noreferrer">
              PMID {p.source_pmid} ↗
            </a>
            {p.score != null && <span>Score {p.score.toFixed(3)}</span>}
            <span
              className={
                citations.some((c) => c.passage_id === p.passage_id)
                  ? "cited"
                  : ""
              }
            >
              {citations.some((c) => c.passage_id === p.passage_id)
                ? "Cited"
                : "Not cited"}
            </span>
          </div>
          <p>
            {p.text ||
              "The archive records this passage ID. Prepare the corpus to display its text."}
          </p>
          <small>{p.passage_id}</small>
        </article>
      ))}
    </div>
  );
}

function Result({ trace: t }: { trace: Trace }) {
  const outcome = t.response_status || t.predicted_label;
  return (
    <article className="panel result">
      <div className="row">
        <h2>{names[t.configuration] || t.configuration}</h2>
        <span className="pill">{t.origin}</span>
      </div>
      <dl>
        <dt>Search query</dt>
        <dd>{t.query || "No search query recorded"}</dd>
        <dt>Latency</dt>
        <dd>
          {t.end_to_end_seconds == null
            ? "Not recorded"
            : t.end_to_end_seconds.toFixed(2) + " s"}
        </dd>
      </dl>
      {t.fallback && (
        <p className="notice">Short rewrite; searched the original question.</p>
      )}
      {t.raw_rewrite && (
        <details>
          <summary>Raw rewrite</summary>
          <p>{t.raw_rewrite}</p>
        </details>
      )}
      {t.execution_error ? (
        <div className="notice" role="status">
          <strong>Answer unavailable</strong>
          <p>{t.execution_error}</p>
        </div>
      ) : (
        <div className="answer">
          <strong>
            {outcome?.toUpperCase() || "Unrecognised output format"}
          </strong>
          <p>{t.generated_answer || "The model returned no answer."}</p>
        </div>
      )}
      <p className="muted">
        Citations:{" "}
        {t.citation_mapping.length
          ? t.citation_mapping
              .map((c) =>
                c.pmid ? c.id + " → PMID " + c.pmid : c.id + " (unresolved)",
              )
              .join(", ")
          : "None emitted"}
        {" · "}Claim support: {t.claim_support || "Not assessed"}
      </p>
      <h3>Evidence supplied to the model</h3>
      <Evidence passages={t.supplied} citations={t.citation_mapping} />
    </article>
  );
}

function Metrics({ data }: { data: Record<string, unknown> }) {
  return (
    <div className="metrics">
      {Object.entries(data).map(([key, val]) => {
        if (val && typeof val === "object" && !Array.isArray(val))
          return (
            <details
              key={key}
              open={[
                "retrieval",
                "single",
                "dialogue",
                "development",
                "held_out",
              ].includes(key)}
            >
              <summary>{key.replaceAll("_", " ")}</summary>
              <Metrics data={val as Record<string, unknown>} />
            </details>
          );
        return (
          <div className="metric" key={key}>
            <span>{key.replaceAll("_", " ")}</span>
            <strong>
              {val == null
                ? "Unavailable"
                : Array.isArray(val)
                  ? val
                      .map((v) =>
                        typeof v === "number"
                          ? Number(v.toFixed(4))
                          : String(v),
                      )
                      .join(" to ")
                  : typeof val === "number"
                    ? Number(val.toFixed(4))
                    : String(val)}
            </strong>
          </div>
        );
      })}
    </div>
  );
}

function ScoreTable({ summary }: { summary: Record<string, unknown> }) {
  const single = summary.single as
    | Record<string, { correct: number; attempted: number; macro_f1: number }>
    | undefined;
  const dialogue = summary.dialogue as
    | Record<
        string,
        {
          successes?: number;
          substantive?: number;
          n: number;
          median_s?: number;
          support_availability?: { available: number; annotated: number };
        }
      >
    | undefined;
  return (
    <>
      {single && (
        <div className="table-scroll">
          <table>
            <caption>Single-turn label performance</caption>
            <thead>
              <tr>
                <th scope="col">Configuration</th>
                <th scope="col">Correct</th>
                <th scope="col">Accuracy</th>
                <th scope="col">Macro-F1</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(single).map(([key, m]) => (
                <tr key={key}>
                  <th scope="row">{names[key]}</th>
                  <td>
                    {m.correct}/{m.attempted}
                  </td>
                  <td>{((100 * m.correct) / m.attempted).toFixed(1)}%</td>
                  <td>{m.macro_f1.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {dialogue && (
        <div className="table-scroll">
          <table>
            <caption>Dialogue outcomes</caption>
            <thead>
              <tr>
                <th scope="col">Configuration</th>
                <th scope="col">Gold passage supplied</th>
                <th scope="col">Task success</th>
                <th scope="col">Median latency</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(dialogue).map(([key, m]) => (
                <tr key={key}>
                  <th scope="row">{names[key]}</th>
                  <td>
                    {m.support_availability
                      ? m.support_availability.available +
                        "/" +
                        m.support_availability.annotated
                      : "Unavailable"}
                  </td>
                  <td>
                    {m.successes == null
                      ? "Not assessed"
                      : m.successes + "/" + m.n}
                  </td>
                  <td>
                    {m.median_s == null
                      ? "Unavailable"
                      : m.median_s.toFixed(2) + " s"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function App() {
  const [view, setView] = useState<(typeof views)[number]>("Ask CQAS");
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<Message[]>([]);
  const [mode, setMode] = useState<keyof typeof modes>("S1");
  const [cases, setCases] = useState<Case[]>([]);
  const [selected, setSelected] = useState("");
  const [traces, setTraces] = useState<Trace[]>([]);
  const [passages, setPassages] = useState<Passage[] | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [ready, setReady] = useState<string>("Checking corpus…");
  const [runs, setRuns] = useState<Run[]>([]);
  const [runId, setRunId] = useState("thesis");
  const [records, setRecords] = useState<Record<string, unknown>[]>([]);
  const [active, setActive] = useState(-1);
  const run = runs.find((r) => r.id === runId);
  useEffect(() => {
    api<{ corpus: { passages: number; exact_manifest_match: boolean } | null }>(
      "status",
    )
      .then((s) =>
        setReady(
          s.corpus
            ? s.corpus.passages.toLocaleString() + " passages ready"
            : "Corpus not prepared",
        ),
      )
      .catch(() => setReady("Backend unavailable"));
    api<Case[]>("cases")
      .then(setCases)
      .catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    if (view === "Experiments")
      api<Run[]>("runs")
        .then(setRuns)
        .catch((e) => setError(e.message));
  }, [view]);
  useEffect(() => {
    if (view !== "Experiments") return;
    let current = true;
    setRecords([]);
    setActive(-1);
    api<Record<string, unknown>[]>("runs/" + runId + "/traces")
      .then((rows) => {
        if (current) setRecords(rows);
      })
      .catch((e) => {
        if (current) setError(e.message);
      });
    return () => {
      current = false;
    };
  }, [runId, view]);
  function switchView(next: typeof view) {
    setView(next);
    setError("");
    setTraces([]);
    setPassages(null);
  }
  function choose(key: string) {
    setSelected(key);
    setTraces([]);
    const found = cases.find((c) => c.dialogue_id + "." + c.turn === key);
    if (found) {
      setQuestion(found.question);
      setHistory(found.history.map((m) => ({ ...m })));
    }
  }
  async function submit(kind: "ask" | "search" | "compare" | "saved") {
    setBusy(kind);
    setError("");
    setPassages(null);
    setTraces([]);
    const payload = { question, history };
    try {
      if (kind === "search")
        setPassages(await api<Passage[]>("search", payload));
      else if (kind === "saved")
        setTraces(await api<Trace[]>("cases/" + selected));
      else if (kind === "compare")
        setTraces(await api<Trace[]>("compare", payload));
      else {
        const trace = await api<Trace>("ask", {
          ...payload,
          configuration: mode,
        });
        setTraces([trace]);
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  }
  const compared = traces.length === 2;
  const difference = !compared
    ? ""
    : traces[0].query !== traces[1].query
      ? "First difference: search query"
      : traces[0].supplied.map((p) => p.passage_id).join() !==
          traces[1].supplied.map((p) => p.passage_id).join()
        ? "First difference: ranked evidence"
        : traces[0].generated_answer !== traces[1].generated_answer
          ? "First difference: generated answer"
          : "No difference in query, evidence order or answer";
  const bars = (run?.summary.retrieval ?? run?.summary.held_out) as
    | Record<string, { n: number; hits: Record<string, number> }>
    | undefined;
  return (
    <>
      <header>
        <div className="shell mast">
          <a className="brand" href="/" aria-label="CQAS home">
            <span className="mark">+</span>
            <span>
              CQAS<small>RESEARCH CONSOLE</small>
            </span>
          </a>
          <span className="status">● {ready}</span>
        </div>
        <nav className="shell" aria-label="Main views">
          {views.map((v) => (
            <button
              key={v}
              className={view === v ? "active" : ""}
              aria-current={view === v ? "page" : undefined}
              disabled={!!busy}
              onClick={() => switchView(v)}
            >
              {v}
            </button>
          ))}
        </nav>
      </header>
      <main className="shell">
        <section className="intro">
          <span className="eyebrow">BIOMEDICAL STUDY QUESTION ANSWERING</span>
          <h1>{view}</h1>
          <p>
            {view === "Ask CQAS"
              ? "Ask about a published study and inspect the abstracts behind the answer."
              : view === "Compare C2 / C3"
                ? "Hold the question and history fixed, then inspect what changes when E5 searches a rewritten query."
                : "Inspect results and traces from the thesis archive and experiments run on this machine."}
          </p>
        </section>
        {view !== "Experiments" && (
          <form
            className="panel composer"
            onSubmit={(event) => {
              event.preventDefault();
              void submit(view === "Ask CQAS" ? "ask" : "compare");
            }}
          >
            {view === "Compare C2 / C3" && (
              <label>
                Thesis case
                <select
                  value={selected}
                  onChange={(e) => choose(e.target.value)}
                  disabled={!!busy}
                >
                  <option value="">Custom question</option>
                  {cases.map((c) => (
                    <option
                      key={c.dialogue_id + "." + c.turn}
                      value={c.dialogue_id + "." + c.turn}
                    >
                      {c.dialogue_id}.{c.turn} · {c.category} — {c.question}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <label>
              {view === "Ask CQAS" ? "Study question" : "Original follow-up"}
              <textarea
                required
                maxLength={8000}
                rows={3}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                disabled={!!busy}
                placeholder="Enter a question about the methods or results…"
              />
            </label>
            {view === "Ask CQAS" && (
              <div className="examples">
                <small>Demo prompts</small>
                {examples.map((q, i) => (
                  <button
                    type="button"
                    key={q}
                    disabled={!!busy}
                    onClick={() => {
                      setHistory([]);
                      setQuestion(q);
                    }}
                  >
                    {
                      [
                        "Reading comprehension study",
                        "Saphenous vein subgroup",
                        "Weekend hospital care",
                      ][i]
                    }
                  </button>
                ))}
              </div>
            )}
            {(history.length > 0 || view === "Compare C2 / C3") && (
              <details open={history.length > 0}>
                <summary>
                  Fixed conversation history ({history.length} messages)
                </summary>
                {history.map((m, i) => (
                  <div className="history" key={i}>
                    <label>
                      {m.role}
                      <textarea
                        rows={2}
                        value={m.content}
                        disabled={!!busy}
                        onChange={(e) =>
                          setHistory(
                            history.map((item, j) =>
                              j === i
                                ? { ...item, content: e.target.value }
                                : item,
                            ),
                          )
                        }
                      />
                    </label>
                  </div>
                ))}
                <div className="actions">
                  <button
                    type="button"
                    className="secondary"
                    disabled={!!busy || history.length >= 24}
                    onClick={() =>
                      setHistory([
                        ...history,
                        {
                          role: history.length % 2 ? "assistant" : "user",
                          content: "",
                        },
                      ])
                    }
                  >
                    Add message
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    disabled={!!busy || !history.length}
                    onClick={() => setHistory([])}
                  >
                    Clear history
                  </button>
                </div>
              </details>
            )}
            <div className="actions">
              {view === "Ask CQAS" && (
                <label>
                  Configuration
                  <select
                    value={mode}
                    disabled={!!busy}
                    onChange={(e) =>
                      setMode(e.target.value as keyof typeof modes)
                    }
                  >
                    {Object.entries(modes).map(([key, label]) => (
                      <option key={key} value={key}>
                        {label}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <button
                className="primary"
                disabled={
                  !!busy ||
                  !question.trim() ||
                  history.some((m) => !m.content.trim())
                }
              >
                {view === "Ask CQAS"
                  ? "Generate answer"
                  : "Run live comparison"}
              </button>
              {view === "Ask CQAS" ? (
                <button
                  type="button"
                  className="secondary"
                  disabled={!!busy || !question.trim()}
                  onClick={() => void submit("search")}
                >
                  Search passages only
                </button>
              ) : (
                <button
                  type="button"
                  className="secondary"
                  disabled={!!busy || !selected}
                  onClick={() => void submit("saved")}
                >
                  Open saved pair
                </button>
              )}
            </div>
          </form>
        )}
        {busy && (
          <p className="notice" role="status">
            {busy === "saved"
              ? "Opening thesis traces…"
              : "Working locally. The first model load can take several minutes."}
          </p>
        )}
        {error && (
          <p className="notice" role="alert">
            {error}
          </p>
        )}
        {difference && <p className="difference">{difference}</p>}
        {!!traces.length && (
          <div className={compared ? "comparison" : "results"}>
            {traces.map((t) => (
              <Result key={t.configuration} trace={t} />
            ))}
          </div>
        )}
        {view === "Ask CQAS" && traces[0]?.generated_answer && (
          <button
            className="secondary follow"
            onClick={() => {
              const t = traces[0];
              setHistory(
                [
                  ...history,
                  { role: "user", content: t.question },
                  { role: "assistant", content: t.generated_answer },
                ].slice(-24) as Message[],
              );
              setQuestion("");
              setMode("C3");
            }}
          >
            Ask a follow-up
          </button>
        )}
        {view === "Ask CQAS" && passages && (
          <section className="panel">
            <h2>Live passage search</h2>
            <p className="muted">
              BM25 retrieval only. No model answer or citations.
            </p>
            <Evidence passages={passages} />
          </section>
        )}
        {view === "Experiments" && (
          <section className="panel">
            {!run ? (
              <p>No completed run records loaded.</p>
            ) : (
              <>
                <div className="actions">
                  <label>
                    Run
                    <select
                      value={runId}
                      onChange={(e) => setRunId(e.target.value)}
                    >
                      {runs.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.origin} · {r.id}
                        </option>
                      ))}
                    </select>
                  </label>
                  <a
                    className="secondary"
                    href={"/api/runs/" + runId + "/export?format=json"}
                  >
                    Export JSON
                  </a>
                  <a
                    className="secondary"
                    href={"/api/runs/" + runId + "/export?format=csv"}
                  >
                    Export CSV
                  </a>
                </div>
                {bars && (
                  <section className="chart">
                    <h2>Held-out source recovery at rank 5</h2>
                    {Object.entries(bars).map(([key, m]) => (
                      <div key={key} className="bar">
                        <span>{key}</span>
                        <progress max={m.n} value={m.hits["5"]} />
                        <strong>
                          {m.hits["5"]}/{m.n}
                        </strong>
                      </div>
                    ))}
                  </section>
                )}
                <ScoreTable summary={run.summary} />
                <details>
                  <summary>All run metrics</summary>
                  <Metrics data={run.summary} />
                </details>
                <h2>Saved traces</h2>
                {records.length ? (
                  <>
                    <label>
                      Trace
                      <select
                        value={active}
                        onChange={(e) => setActive(Number(e.target.value))}
                      >
                        <option value={-1}>
                          Select one of {records.length} records
                        </option>
                        {records.map((r, i) => (
                          <option key={i} value={i}>
                            {String(r.configuration ?? r.method ?? "")} ·{" "}
                            {String(
                              r.turn_id ??
                                r.question_pmid ??
                                r.query_pmid ??
                                i + 1,
                            )}{" "}
                            · {String(r.question ?? r.passage_id ?? "")}
                          </option>
                        ))}
                      </select>
                    </label>
                    {active >= 0 && records[active] && (
                      <>
                        {Array.isArray(records[active].citation_mapping) && (
                          <Result trace={records[active] as unknown as Trace} />
                        )}
                        <details>
                          <summary>Inspect trace JSON</summary>
                          <pre>{JSON.stringify(records[active], null, 2)}</pre>
                        </details>
                      </>
                    )}
                  </>
                ) : (
                  <p className="muted">No traces available for this run.</p>
                )}
              </>
            )}
          </section>
        )}
      </main>
      <footer className="shell">
        CQAS · MSc research prototype · For study interpretation, not personal
        medical advice.
      </footer>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
