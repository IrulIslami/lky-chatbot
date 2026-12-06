import re
import streamlit as st
from router import ask

st.set_page_config(page_title="What Would Lee Kuan Yew Do?", page_icon="🤖")
st.title("What Would Lee Kuan Yew Do?")
st.warning(
    "**For an AI challenge assessment only.** This is an AI simulation, not Lee Kuan Yew. "
    "It answers from a very small collection of documents (15 speeches, interviews and "
    "commentary pieces, 1965-2015), so its coverage is limited. "
    "Its answers **do not reflect his real opinions, or anyone's real opinions**, and may be "
    "inaccurate or hallucinated. Check anything important against the original sources. "
    "It is not endorsed by his family or any Singapore agency.",
    icon="⚠️",
)

LABELS = {"grounded": "Grounded in sources", "extrapolation": "Extrapolation, not his documented words",
          "decline": "Declined", "meta": "About this bot", "not_covered": "Not covered directly by the sources",}

if "history" not in st.session_state:
    st.session_state.history = []

def show_sources(sources, text):
    if not sources:
        return
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    with st.expander("Sources"):
        for n, c in enumerate(sources, 1):
            status = "cited" if n in cited else "also retrieved"
            st.markdown(f"**[{n}] {c['title']}** ({c['year']}, {c['kind']}), {status}")
            st.caption(c["text"][:400] + "...")

def show_assistant(m):
    st.markdown(m["text"])
    st.caption(LABELS[m["path"]])
    show_sources(m["sources"], m["text"])

for m in st.session_state.history:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["text"])
        else:
            show_assistant(m)

if q := st.chat_input("Ask Something..."):
    st.session_state.history.append({"role": "user", "text": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                r = ask(q)
        except Exception as e:      # e.g. rate limit from the free tier
            st.error(f"Something went wrong ({type(e).__name__}). Wait a moment and try again.")
            st.stop()
        m = {"role": "assistant", "text": r["answer"], "path": r["path"], "sources": r["sources"]}
        show_assistant(m)
    st.session_state.history.append(m)