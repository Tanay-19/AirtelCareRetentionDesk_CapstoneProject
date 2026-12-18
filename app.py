import json
import streamlit as st
from guards import guard
from rag import chunks,answer,FALLBACK,REFUSAL

@st.cache_resource
def load_store():
    return chunks()

def main():
    st.title("Airtel Care Desk")
    question=st.text_input("Ask the care desk",key="question")
    if "history" not in st.session_state: st.session_state.history=[]
    if st.button("Ask",key="ask"):
        decision=guard(question)
        if decision!="allow":
            outcome="Blocked: "+decision
            st.warning(outcome)
        else:
            with open("outputs/rag_choice.json",encoding="utf-8") as f: choice=json.load(f)
            response=answer(question,load_store(),choice["strategy"],choice["k"],choice["threshold"])
            outcome=response
            if response in (FALLBACK,REFUSAL): st.error(response)
            else: st.success(response)
        st.session_state.history.append({"question":question,"outcome":outcome})
    st.sidebar.markdown("### Conversation history")
    for item in st.session_state.history:
        st.sidebar.markdown("**Q:** "+item["question"])
        st.sidebar.markdown("**A:** "+item["outcome"])
        st.sidebar.divider()

if __name__=="__main__": main()
