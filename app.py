import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from guards import guard
import mock_llm
from rag import (
    FALLBACK_REPLY,
    _build_grounded_prompt,
    _rank_chunks,
    chunk_articles,
    chunk_windows,
)

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_care_store():
    choice_path = BASE_DIR / "outputs" / "rag_choice.json"
    if choice_path.exists():
        cfg = json.loads(choice_path.read_text(encoding="utf-8"))
    else:
        cfg = {"strategy": "article", "k": 3, "threshold": 0.40}

    kb_df = pd.read_csv(BASE_DIR / "data" / "kb_articles.csv")
    strategy = str(cfg.get("strategy", "article"))
    k = int(cfg.get("k", 3))
    threshold = float(cfg.get("threshold", 0.40))

    chunks = chunk_windows(kb_df) if strategy == "window" else chunk_articles(kb_df)
    vecs = np.array(
        [np.asarray(mock_llm.hash_embed(c["text"]), dtype=float) for c in chunks]
    )
    return {
        "strategy": strategy,
        "k": k,
        "threshold": threshold,
        "chunks": chunks,
        "vecs": vecs,
    }


def _answer_with_store(question, store):
    q_vec = np.asarray(mock_llm.hash_embed(question), dtype=float)
    order, sims = _rank_chunks(q_vec, store["vecs"])
    top_sim = float(sims[order[0]]) if len(order) > 0 else -1.0
    if top_sim < store["threshold"]:
        return FALLBACK_REPLY

    top_indices = order[: store["k"]]
    chunk_texts = [store["chunks"][int(idx)]["text"] for idx in top_indices]
    prompt = _build_grounded_prompt(chunk_texts, question)
    return str(mock_llm.mock_answer(prompt)).strip()


def main():
    st.title("Airtel Care Assistant")
    store = load_care_store()

    if "history" not in st.session_state:
        st.session_state["history"] = []

    question = st.text_input("Ask the care desk", key="question")
    ask_clicked = st.button("Ask", key="ask")

    if ask_clicked:
        q_text = "" if question is None else str(question)
        decision = guard(q_text)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
        else:
            answer = _answer_with_store(q_text, store)
            if answer == FALLBACK_REPLY or answer.startswith("I cannot comply"):
                outcome = answer
                st.error(answer)
            else:
                outcome = answer
                st.success(answer)

        st.session_state["history"].append({"question": q_text, "outcome": outcome})

    for item in reversed(st.session_state["history"]):
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()