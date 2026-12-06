"""Freeze 12 constructed study-abstract dialogues before model inference.

A higher-level prompt is followed by two scored follow-ups. Fixed replies provide
context for later questions. The gold values and supporting passage IDs are
held back from generation.
"""
import argparse
from pathlib import Path
import re

from .heldout import save_json
from .run_retrieval_pilot import corpus, load_dataset, token_length_function

# Dialogue ID, primary category, topic(s), initial reply, two question/reference turns.
# For an answer, record the expected number and regex identifying the supporting sentence.
DIALOGUES = [
    ("D01", "Reference resolution",
     "I'm reading the study on improving reading comprehension in adults with mild intellectual disabilities.",
     "The study describes a reading comprehension programme for adults with mild intellectual disabilities.",
     ("How many adults took part?", "answer", "38", "17910536", r"\b38 adults\b", "The methods report 38 adult participants."),
     ("How many lessons did they schedule?", "answer", "15", "17910536", r"\b15 weekly lessons\b", "")),
    ("D02", "Reference resolution",
     "I'm looking at the group interviews about using colours to describe knee osteoarthritis pain.",
     "The paper examines how patients with knee osteoarthritis use colour when discussing pain.",
     ("How many patients took part in those interviews?", "answer", "17", "23495128", r"\b17 patients\b", "The paper describes interviews with 17 patients."),
     ("How many group interviews did they hold?", "answer", "6", "23495128", r"\bsix group interviews\b", "")),
    ("D03", "Added constraint",
     "I'm reviewing the small saphenous vein study comparing access above and below mid-calf.",
     "The researchers compared two access sites in the small saphenous vein study.",
     ("If I only include the below-mid-calf group, how many patients is that?", "answer", "26", "22504515", r"BMC, n\s*=\s*26", "There were 26 patients in the below-mid-calf group."),
     ("And how many were in the above-mid-calf group?", "answer", "33", "22504515", r"AMC, n\s*=\s*33", "")),
    ("D04", "Added constraint",
     "I am looking at the paper on biofeedback training and sport performance in athletes.",
     "That study compares athletes receiving biofeedback training with a control group.",
     ("How many athletes were in the experimental group only?", "answer", "18", "26200172", r"\b18 athletes\b", "The experimental group consisted of 18 athletes."),
     ("How many were in the control group instead?", "answer", "21", "26200172", r"\b21 athletes\b", "")),
    ("D05", "Correction",
     "I want to compare sample sizes in two published studies. Start with the study on the link between sublingual varices and hypertension.",
     "That is the study of sublingual varices and hypertension in dental patients.",
     ("Actually, use the low-tone sudden deafness study on progression to Meniere's disease. How many patients were included?", "answer", "184", "18274917", r"\b184 patients\b", "The low-tone sudden deafness study assessed 184 patients."),
     ("How many groups did they divide those patients into?", "answer", "2", "18274917", r"\bdivided into two groups\b", "")),
    ("D06", "Correction",
     "I want to know the sample size per site in the study on education for obstetric practice.",
     "You are referring to the study of the Perinatal Education Programme.",
     ("Sorry, I meant the Ontario study about socioeconomic status and postpartum learning needs. How many women were recruited at each hospital?", "answer", "250", "15918864", r"\b250 women\b", "Recruitment was set at 250 women per hospital."),
     ("Across how many hospitals?", "answer", "5", "15918864", r"\b5 hospitals\b", "")),
    ("D07", "Topic change",
     "Let's look at the work on late replacement of a pulmonary valve after repair of tetralogy of Fallot.",
     "We are discussing the article on pulmonary valve replacement in adults after repair.",
     ("New topic. In the study of delay before transfer to rehabilitation after proximal femur fracture, how many patients were studied?", "answer", "455", "11833948", r"\b455 patients\b", "The proximal femur fracture study included 455 patients."),
     ("What percentage of them went to a rehabilitation ward?", "answer", "58", "11833948", r"\b58\s*%\s+of\s+455", "")),
    ("D08", "Topic change",
     "I'd like to review the study of alexithymia and medically unexplained physical symptoms.",
     "That study investigates unexplained physical symptoms in general medical outpatients.",
     ("Switch to the DASH analysis on calorie requirements for African American women. How many women were in that analysis?", "answer", "206", "22668852", r"\b206 women\b", "The calorie requirements analysis included 206 women."),
     ("How many dietary patterns were compared in that trial?", "answer", "3", "22668852", r"\b3 dietary patterns\b", "")),
    ("D09", "Clarification required",
     "I have two abstracts open: informed consent for total hip arthroplasty and ambulatory processes of care for chronic disease.",
     "Those are two studies on different topics. One concerns recall after informed consent and the other concerns quality-of-life outcomes.",
     ("How many patients did the study include?", "clarify", "", "", "", "Do you mean the hip arthroplasty consent study or the chronic disease care study?"),
     ("The hip arthroplasty consent study. How many patients were given written information?", "answer", "61", "12484580", r"\b61 patients were given w", "")),
    ("D10", "Clarification required",
     "I have the study comparing patients cared for by laparoscopic specialists versus general surgeons for acute cholecystitis.",
     "The study compares two groups defined by the type of surgeon providing care.",
     ("How many patients were in that group?", "clarify", "", "", "", "Which group do you mean, the laparoscopic specialists' group or the general surgeons' group?"),
     ("The group treated by laparoscopic specialists. How many?", "answer", "48", "12098035", r"\b48 were cared for\b", "")),
    ("D11", "Insufficient evidence",
     "I am looking at the knee trauma study on magnetic resonance imaging and diagnostic arthroscopy when radiographs are negative.",
     "The researchers retrospectively selected patients with acute knee trauma and negative conventional radiographs.",
     ("What was the median body mass index of the study participants?", "insufficient", "", "9465206", "", "The indexed abstract does not provide their median body mass index."),
     ("How many patients were selected?", "answer", "70", "9465206", r"\b70 patients\b", "")),
    ("D12", "Insufficient evidence",
     "I am reading the study of cerebrovascular stroke and bedside assessment for aspiration.",
     "The study compares bedside assessment with videofluoroscopy following acute stroke.",
     ("What was the median number of years of formal education for the participants?", "insufficient", "", "16296668", "", "The indexed abstract does not report participants' years of education."),
     ("How many patients underwent videofluoroscopy?", "answer", "94", "16296668", r"\b94 patients underwent videofluoroscopy\b", "")),
]


def freeze_dialogues(passages, test_ids, retrieval_ids):
    by_pmid = {}
    for pid, pmid, text in passages:
        by_pmid.setdefault(pmid, []).append((pid, text))
    plan = []
    for did, category, opening, first_reply, *followups in DIALOGUES:
        history = [{"role": "user", "content": opening}, {"role": "assistant", "content": first_reply}]
        for i, (question, status, value, pmid, evidence, reply) in enumerate(followups, 2):
            if pmid:
                assert pmid in test_ids and pmid not in retrieval_ids, pmid
            pids = [p for p, t in by_pmid.get(pmid, []) if evidence and re.search(evidence, t, re.I)]
            if status == "answer" and not pids:
                raise ValueError(f"No matching reference passage for {did} turn {i}.")
            plan.append({
                "dialogue_id": did, "turn": i, "category": category, "designated": i == 2,
                "history": history[:], "question": question, "expected_status": status,
                "expected_number": value, "reference_pmid": pmid or None, "gold_passage_ids": pids,
            })
            history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": reply}])
    return plan


def main():
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    records, test_ids = load_dataset(args.data_dir)
    length, _ = token_length_function(args.models_dir, False)
    passages = corpus(records, length, 200)
    split = json.loads((args.output_dir / "sample_manifest.json").read_text())
    plan = freeze_dialogues(passages, test_ids, set(split["retrieval_pmids"]))
    save_json(args.output_dir / "dialogue_manifest.json", plan)
    print(f"{len(plan)} frozen follow-ups in {len(DIALOGUES)} dialogues")


if __name__ == "__main__":
    main()
