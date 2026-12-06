import re

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
ANSWER_LIMIT = 48
REWRITE_LIMIT = 40
INPUT_LIMIT = 8192
RETRIEVAL_DEPTH = 5
SINGLE_CONFIGS = {"S0": None, "S1": "bm25", "S2": "e5", "S3": "biomedical"}

SINGLE = (
    "You are answering a research question about a published biomedical study. "
    "Begin with Label: yes, Label: no, or Label: maybe. Choose maybe for an uncertain or mixed result. "
    "Then write Reason: followed by one short sentence explaining your answer. "
    "Discuss the report as a study and avoid personal medical advice."
)
GUIDANCE = {
    False: "Use your knowledge of the question.",
    True: "Use the supplied abstract passages as evidence. Preserve the study population and outcome.",
}
DIALOGUE = (
    "Answer a question about the methods or results of a specific published study. Use the conversation to "
    "identify the intended study and subgroup. Use only the retrieved passages as evidence. "
    "Return a single line in one of three formats. "
    "ANSWER: <number> [P1] if the requested number is supported. Replace P1 with the supporting passage ID. "
    "CLARIFY: <short question> if the intended study or group is ambiguous. "
    "INSUFFICIENT: <missing detail> if the requested number is not supported by the passages for that study. "
    "Give just the requested number for an ANSWER, with its identifier."
)
REWRITE = (
    "Rewrite the final question as one concise, standalone search query about a specific study. "
    "Include the study topic and relevant group or comparison from the conversation. "
    "Use the most recent topic and corrections. If it is ambiguous, retain the candidate topics or groups "
    "without choosing between them. Return just the search query. Give no answer."
)
LABEL_RE = re.compile(r"^\s*(?:[*#]+\s*)?(?:label\s*[:=-]\s*(?:\*\*)?)?(yes|no|maybe)\b", re.I)
STATUS_RE = re.compile(r"^\s*(?:\*\*)?(answer|clarify|insufficient)\s*[:=-]\s*(?:\*\*)?", re.I)


def rewrite_question(generator, item):
    prompt = [{"role": "system", "content": REWRITE}, *item["history"], {"role": "user", "content": item["question"]}]
    [prediction], elapsed = generator.run([prompt], REWRITE_LIMIT)
    query = prediction.splitlines()[0].strip() if prediction else ""
    query = re.sub(r"(?i)^(rewritten (?:query|question)|search query|query)\s*:\s*", "", query)
    fallback = len(query.split()) < 3
    return (item["question"] if fallback else query), prediction, elapsed, fallback


