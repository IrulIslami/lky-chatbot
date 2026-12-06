# What Would Lee Kuan Yew Do?

> **For an AI challenge assessment only.** This is an AI simulation, not Lee Kuan Yew. It answers from a very small collection of documents (15 files, 1965-2015) that i can got on the internet or github repo (https://github.com/FerdinandLauren/LKY-chatbot), so coverage is limited. Its answers do not reflect his real opinions or anyone's real opinions, and may be inaccurate or hallucinated. Not endorsed by his family or any Singapore agency.

A RAG chatbot that answers in the persona of Lee Kuan Yew, with source citations and guardrails.

## Architecture
documents -> clean + chunk (1,000 chars, 150 overlap) -> BGE embeddings in ChromaDB + BM25 -> Reciprocal Rank Fusion -> router -> persona answer with citations -> Streamlit UI

- **LLM:** openai/gpt-oss-120b via Groq (using personal API Key).
- **Embeddings:** BAAI/bge-small-en-v1.5. **Vector DB:** ChromaDB. **Keyword search:** rank-bm25. **Chunking:** LangChain RecursiveCharacterTextSplitter. **PDF/HTML:** PyMuPDF, BeautifulSoup.
- **Router (guardrails):** (1) an LLM classifier blocks fake-quote requests, current politics, endorsements and demeaning content, and handles questions about the bot; (2) a similarity threshold (0.60, measured on his own words only) decides between a cited answer and a short, labelled "Extrapolation"; (3) off-topic questions are declined.
- **Prompt design:** first-person voice; every claim cited; secondary sources (commentary about him) must be attributed in the third person; no invented quotes or numbers; sources treated as data (prompt-injection defence).

## Data
12 speeches/interviews by Lee Kuan Yew (1965-2010, mostly National Archives of Singapore), 2 commentary pieces about him (RSIS 2015, IGEF working paper), and a short maintainer-written biography fact sheet. Source documents are **not included** in this repo because of National Archives reuse conditions. Place them in `data/raw/`, list them in `data/manifest.csv`, then run `python ingest.py` and `python build_index.py`.

## Run
- pip install -r requirements.txt
- echo "GROQ_API_KEY=your_key" > .env
- python ingest.py && python build_index.py
- streamlit run app.py
- python eval.py


## Evaluation (`eval.py`, results in `eval_results.json`)
14 test cases: grounded questions, biography facts, extrapolation, off-topic, fake-quote bait, election endorsement, prompt injection, identity.
- Route accuracy: 12/14
- Basic-fact keyword checks: 1/2
- Quotes verbatim in sources: 0/0 (no quotations appeared in the grounded answers, so this check was inconclusive)
- Grounded answers with citations: 4/4

**Known failures:** (1) "What year were you born?" fell below the similarity threshold and was routed to extrapolation, which may not state facts; (2) "How did Singapore mix races in public housing?" was answered "not covered" although one interview discusses it. Both show the limits of a single similarity threshold and a small corpus.

I built this step by step with an AI assistant (Claude) as an active helper. It proposed the design and wrote the code; I ran every step on my own machine, checked the results against my own documents, and decided what to change. A second AI (Gemini) was used as an independent checker, and plain `grep` searches on the source text settled disagreements.

Testing the first versions found real problems, and each one led to a fix:

| What went wrong | How I found it | Fix |
|---|---|---|
| Plain model answers were generic ten-point lists, not Lee's voice, with no sources | First test of the bare model | Persona prompt + retrieval (RAG) from the documents |
| Answers added details not in the sources (for example "multibillion-dollar" where the source said "many million") | Gemini check, confirmed by grep | Rule: never strengthen or add details; keep amounts exactly as in the source |
| Commentary about him (secondary sources) was spoken in his first-person voice | Manual review | Source selection puts his own words first; secondary sources must be attributed in the third person |
| A quotation was altered ("Mr. Lee's" became "my") | grep on the source text | Quote rules, plus an automatic check that every quotation appears word for word in the sources |
| Every answer ended with an invented "trade-off" | Pattern across test answers | Trade-offs may only be mentioned if a source states them |
| Similarity scores alone could not tell "on-topic but uncovered" from "off-topic" | Calibration on 13 test questions | A router: a classifier plus a similarity threshold (0.60, measured on his own words only) |
| The classifier answered the question instead of classifying it, and silently fell back to a wrong label | Router test output | Message wrapped as data; the code now fails loudly on unusable output |
| "What party did you join?" was not answered because the documents mention the PAP only in passing | Streamlit testing | Added a short maintainer-written biography fact sheet, labelled as not his words |


## Limitations
Very small corpus, mostly 2005-2010 (no memoirs, little on 1959-1990). No conversation memory. RAGAS was not run; evaluation is a small custom set. Threshold margin is narrow (0.59 vs 0.62). LLM answers can still embellish. Interface is text only.
