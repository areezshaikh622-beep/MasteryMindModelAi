import streamlit as st
from pypdf import PdfReader
from tutor_engine import MasteryMindEngine

DEFAULT_CONCEPTS = [
    {
        "id": 1,
        "title": "Closed Electric Circuits",
        "reference": "An electric circuit needs a closed loop so charge can flow continuously from the battery and back.",
        "curveball": "What happens to current everywhere in a single loop if you insert one open switch?",
    },
    {
        "id": 2,
        "title": "Voltage and Current",
        "reference": "Voltage is the electrical potential difference that pushes charge through resistance in a circuit.",
        "curveball": "If you double the resistance while keeping voltage fixed, what happens to current?",
    },
    {
        "id": 3,
        "title": "Series vs Parallel Loops",
        "reference": "In a parallel circuit each branch gets the full battery voltage, so one broken branch leaves others working.",
        "curveball": "Why do household outlets use parallel wiring instead of one series loop?",
    },
]

def extract_concepts_from_pdf(uploaded_file, max_concepts: int = 5):
    reader = PdfReader(uploaded_file)
    text = " ".join((page.extract_text() or "") for page in reader.pages)
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 45]
    concepts = []
    for idx, sent in enumerate(sentences[:max_concepts], start=1):
        title = " ".join(sent.split()[:5]).strip(",;:")
        concepts.append(
            {
                "id": idx,
                "title": title,
                "reference": sent + ".",
                "curveball": f"What would change if a key condition in '{title}' failed?",
            }
        )
    return concepts if concepts else DEFAULT_CONCEPTS

st.set_page_config(page_title="MasteryMind AI Tutor", layout="wide")
st.title("MasteryMind AI Tutor")
st.caption("Teach each concept in plain English. Concepts unlock at 85%+ mastery.")

if "engine" not in st.session_state:
    st.session_state.engine = MasteryMindEngine()
if "concepts" not in st.session_state:
    st.session_state.concepts = DEFAULT_CONCEPTS
if "mastery_map" not in st.session_state:
    st.session_state.mastery_map = {c["id"]: 0.0 for c in st.session_state.concepts}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_idx" not in st.session_state:
    st.session_state.active_idx = 0

with st.sidebar:
    st.header("Notes & Mastery")
    uploaded = st.file_uploader("Upload class notes (PDF)", type=["pdf"])
    if uploaded is not None and st.button("Load PDF concepts"):
        st.session_state.concepts = extract_concepts_from_pdf(uploaded)
        st.session_state.mastery_map = {c["id"]: 0.0 for c in st.session_state.concepts}
        st.session_state.active_idx = 0
        st.session_state.messages = []

    readiness = (
        sum(st.session_state.mastery_map.values()) / len(st.session_state.mastery_map)
        if st.session_state.mastery_map
        else 0.0
    )
    st.metric("Exam Readiness", f"{readiness * 100:.1f}%")
    st.progress(min(1.0, max(0.0, readiness)))

    st.subheader("Concept Lock Status")
    for idx, c in enumerate(st.session_state.concepts):
        unlocked = idx == 0 or st.session_state.mastery_map[st.session_state.concepts[idx - 1]["id"]] >= 0.85
        score_pct = st.session_state.mastery_map[c["id"]] * 100
        badge = "Unlocked" if unlocked else "Locked"
        if st.button(f"{c['id']}. {c['title']} ({badge} - {score_pct:.0f}%)", disabled=not unlocked, key=f"c_{c['id']}"):
            st.session_state.active_idx = idx

active = st.session_state.concepts[st.session_state.active_idx]
st.subheader(f"Active Concept {active['id']}: {active['title']}")
st.info("Explain this concept in simple, plain English as if teaching a beginner.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "result" in msg:
            res = msg["result"]
            st.progress(res["feynman_score"], text=f"Clarity Score: {res['feynman_score'] * 100:.1f}%")
            st.caption(
                f"Status: {res['status']} | P(Mastery): {res['p_mastery'] * 100:.1f}% | "
                + ", ".join(f"{k}: {v:.2f}" for k, v in res["errors"].items())
            )

prompt = st.chat_input("Type your plain-English explanation...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    res = st.session_state.engine.grade_attempt(
        concept_id=active["id"],
        reference=active["reference"],
        student_answer=prompt,
        curveball_q=active["curveball"],
    )
    st.session_state.mastery_map[active["id"]] = max(res["feynman_score"], res["p_mastery"])
    st.session_state.messages.append({"role": "assistant", "content": res["reply"], "result": res})
    st.rerun()
