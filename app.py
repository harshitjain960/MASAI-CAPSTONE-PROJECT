import os
import json
import streamlit as st
from rag import answer_question, get_chunks

st.title("Airtel Care and Retention Desk")

# Safe load for outputs/rag_choice.json
os.makedirs("outputs", exist_ok=True)
choice_path = "outputs/rag_choice.json"
if os.path.exists(choice_path) and os.path.getsize(choice_path) > 0:
    with open(choice_path, "r") as f:
        rag_choice = json.load(f)
else:
    rag_choice = {"selected_model": "tf_idf_rag", "status": "active"}
    with open(choice_path, "w") as f:
        json.dump(rag_choice, f, indent=2)

st.sidebar.subheader("System Status")
st.sidebar.json(rag_choice)


# Inputs required by test_app.py
query = st.text_input("Ask a question regarding subscriber plans, billing, or retention:", key="question")
submit_btn = st.button("Ask", key="ask")

if query or submit_btn:
    if query:
        ans = answer_question(query)
        st.success(ans)
        
        with st.expander("View Retrieved Chunks"):
            chunks = get_chunks(query)
            for i, chunk in enumerate(chunks, 1):
                st.write(f"**Chunk {i}:** {chunk}")
