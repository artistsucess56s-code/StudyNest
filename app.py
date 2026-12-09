"""
StudyLM - a NotebookLM-style research assistant built with Streamlit.

Features
- Upload sources (PDF, DOCX, TXT, MD), add website URLs, or paste text
- Turn individual sources on/off
- Source-grounded chat with [S1]-style citations
- Studio: summary, briefing, study guide, FAQ, timeline, mind map
- Extras: quiz mode, flashcards (CSV export), audio overview (2-host script + MP3),
  explanation level, output language, chat export

Run:  streamlit run app.py
"""

import csv
import io
import json
import os

import requests
import streamlit as st
from bs4 import BeautifulSoup
from docx import Document
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()  # reads .env for local development

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="StudyLM", page_icon="📓", layout="wide")

DEFAULT_MODEL = "gemini-3.5-flash-lite"  # change in the sidebar if Google retires it
MAX_CONTEXT_CHARS = 400_000  # safety limit for "whole notebook" tools
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
def init_state():
    defaults = {
        "sources": [],  # list of dicts: id, name, text, active
        "next_id": 1,
        "processed_files": set(),
        "messages": [],
        "quiz": None,
        "flashcards": None,
        "audio_script": None,
        "audio_bytes": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# --------------------------------------------------------------------------
# API key + client
# --------------------------------------------------------------------------
def get_api_key(manual_key: str = "") -> str:
    """Priority: sidebar input > Streamlit secrets > environment variable."""
    if manual_key.strip():
        return manual_key.strip()
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


def make_client(api_key: str):
    return genai.Client(api_key=api_key)


def call_llm(client, model, prompt, system=None, json_mode=False) -> str:
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0.3,
        response_mime_type="application/json" if json_mode else None,
    )
    response = client.models.generate_content(model=model, contents=prompt, config=config)
    return response.text or ""


def stream_llm(client, model, prompt, system=None):
    config = types.GenerateContentConfig(system_instruction=system, temperature=0.3)
    for chunk in client.models.generate_content_stream(model=model, contents=prompt, config=config):
        if chunk.text:
            yield chunk.text


def system_prompt(level: str, language: str) -> str:
    return (
        "You are a careful research assistant. Use ONLY the provided sources. "
        "If the answer is not in the sources, say you could not find it. "
        "Cite sources inline like [S1], [S2]. "
        f"Explain at this level: {level}. Respond in {language}."
    )


# --------------------------------------------------------------------------
# Source loading
# --------------------------------------------------------------------------
def read_pdf(file) -> str:
    reader = PdfReader(file)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def ocr_pdf_with_gemini(pdf_bytes: bytes) -> str:
    """Fallback for scanned PDFs: let Gemini read the PDF directly."""
    key = get_api_key(manual_key)
    if not key:
        return ""
    client = make_client(key)
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            "Transcribe all the text in this document. Return only the text.",
        ],
    )
    return response.text or ""


def read_docx(file) -> str:
    doc = Document(file)
    return "\n".join(p.text for p in doc.paragraphs)


def read_url(url: str) -> str:
    resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 StudyLM"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def add_source(name: str, text: str):
    if not text.strip():
        st.warning(f"'{name}' has no readable text (scanned PDF or empty page?).")
        return
    sid = f"S{st.session_state.next_id}"
    st.session_state.next_id += 1
    st.session_state.sources.append({"id": sid, "name": name, "text": text, "active": True})


def handle_uploads(files):
    for f in files:
        key = (f.name, f.size)
        if key in st.session_state.processed_files:
            continue
        try:
            ext = f.name.lower().rsplit(".", 1)[-1]
            if ext == "pdf":
                data = f.getvalue()
                text = read_pdf(io.BytesIO(data))
                if not text.strip():
                    with st.spinner(f"No text layer in {f.name}, reading it with AI..."):
                        text = ocr_pdf_with_gemini(data)
            elif ext == "docx":
                text = read_docx(f)
            else:
                text = f.read().decode("utf-8", errors="ignore")
            st.session_state.processed_files.add(key)
            add_source(f.name, text)
        except Exception as e:
            st.error(f"Could not read {f.name}: {e}")


def active_sources():
    return [s for s in st.session_state.sources if s["active"]]


# --------------------------------------------------------------------------
# Retrieval (TF-IDF, no extra API cost)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def chunk_text(text: str):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def retrieve(query: str, k: int = 6):
    """Return the k most relevant chunks as (source, chunk_index, text)."""
    pool = []
    for s in active_sources():
        for i, chunk in enumerate(chunk_text(s["text"])):
            pool.append((s, i, chunk))
    if not pool:
        return []
    try:
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform([c for _, _, c in pool] + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        top = scores.argsort()[::-1][:k]
        return [pool[i] for i in top]
    except ValueError:
        return pool[:k]


def full_context() -> str:
    parts = [f"[{s['id']}: {s['name']}]\n{s['text']}" for s in active_sources()]
    return "\n\n".join(parts)[:MAX_CONTEXT_CHARS]


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("📓 StudyLM")

    st.subheader("⚙️ Settings")
    manual_key = st.text_input(
        "Gemini API key",
        type="password",
        help="Leave empty to use .env / Streamlit secrets. Get a key at aistudio.google.com",
    )
    model = st.text_input("Model", value=DEFAULT_MODEL)
    level = st.selectbox("Explanation level", ["Simple (ELI5)", "Student", "Expert"], index=1)
    language = st.selectbox(
        "Output language", ["English", "Urdu", "Pashto", "Arabic", "Hindi", "French", "Spanish"]
    )

    st.subheader("📚 Sources")
    uploads = st.file_uploader(
        "Upload files", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    if uploads:
        handle_uploads(uploads)

    url = st.text_input("Add website URL")
    if st.button("Add URL") and url:
        if not url.startswith(("http://", "https://")):
            st.error("Enter a full link starting with https://")
        else:
            try:
                with st.spinner("Fetching page..."):
                    add_source(url, read_url(url))
            except Exception as e:
                st.error(f"Could not fetch URL: {e}")

    with st.expander("Paste text"):
        pasted_title = st.text_input("Title", value="Pasted text")
        pasted = st.text_area("Text", height=120)
        if st.button("Add pasted text") and pasted:
            add_source(pasted_title, pasted)

    for s in list(st.session_state.sources):
        c1, c2 = st.columns([5, 1])
        s["active"] = c1.checkbox(f"{s['id']} · {s['name'][:28]}", value=s["active"], key=f"chk_{s['id']}")
        if c2.button("🗑", key=f"del_{s['id']}"):
            st.session_state.sources.remove(s)
            st.rerun()

    if st.session_state.sources and st.button("Clear everything"):
        for k in ["sources", "messages", "quiz", "flashcards", "audio_script", "audio_bytes"]:
            st.session_state[k] = [] if k in ("sources", "messages") else None
        st.session_state.processed_files = set()
        st.session_state.next_id = 1
        st.rerun()

api_key = get_api_key(manual_key)
client = make_client(api_key) if api_key else None
sys_prompt = system_prompt(level, language)

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.header("Your notebook")

if not api_key:
    st.info("Add your Gemini API key in the sidebar (or in .env) to start.")
if not active_sources():
    st.info("Add at least one source in the sidebar to begin.")

tab_chat, tab_studio, tab_quiz, tab_audio = st.tabs(
    ["💬 Chat", "🎓 Studio", "📝 Quiz & Flashcards", "🎧 Audio Overview"]
)
ready = bool(client and active_sources())

# ---------------------------- Chat ----------------------------------------
with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask something about your sources", disabled=not ready)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        hits = retrieve(question)
        context = "\n\n".join(f"[{s['id']}: {s['name']}, part {i + 1}]\n{c}" for s, i, c in hits)
        history = "\n".join(f"{m['role']}: {m['content']}" for m in st.session_state.messages[-7:-1])
        prompt = (
            f"SOURCES:\n{context}\n\nCONVERSATION SO FAR:\n{history}\n\n"
            f"QUESTION: {question}\n\nAnswer using the sources and cite them."
        )

        with st.chat_message("assistant"):
            try:
                answer = st.write_stream(stream_llm(client, model, prompt, sys_prompt))
                with st.expander("Passages used"):
                    for s, i, c in hits:
                        st.markdown(f"**{s['id']} · {s['name']} (part {i + 1})**")
                        st.caption(c[:500] + ("..." if len(c) > 500 else ""))
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"API error: {e}")

    if st.session_state.messages:
        export = "\n\n".join(f"**{m['role'].title()}:** {m['content']}" for m in st.session_state.messages)
        st.download_button("⬇️ Export chat (.md)", export, file_name="chat.md")

# ---------------------------- Studio --------------------------------------
STUDIO_PROMPTS = {
    "Summary": "Write a clear summary of the sources with the key points as bullets.",
    "Briefing doc": "Write a briefing document: overview, key themes, important details, and open questions.",
    "Study guide": (
        "Create a study guide: key concepts with short definitions, a glossary, "
        "and 5 short-answer practice questions with answers."
    ),
    "FAQ": "Write an FAQ with the 10 most useful questions and answers about these sources.",
    "Timeline": "Build a chronological timeline of events or steps. If there are no dates, order logically.",
}

with tab_studio:
    st.caption("Generate content from all active sources.")
    choice = st.selectbox("Output type", list(STUDIO_PROMPTS) + ["Mind map"])
    if st.button("Generate", disabled=not ready, key="gen_studio"):
        try:
            with st.spinner("Thinking..."):
                if choice == "Mind map":
                    prompt = (
                        f"SOURCES:\n{full_context()}\n\n"
                        "Create a mind map of the main topics as Graphviz DOT code. "
                        "Use 'digraph G { rankdir=LR; ... }', max 25 nodes, short labels. "
                        "Return ONLY the DOT code, no explanation."
                    )
                    dot = call_llm(client, model, prompt, sys_prompt)
                    dot = dot.replace("```dot", "").replace("```graphviz", "").replace("```", "").strip()
                    st.graphviz_chart(dot, use_container_width=True)
                    st.download_button("⬇️ Download DOT", dot, file_name="mindmap.dot")
                else:
                    prompt = f"SOURCES:\n{full_context()}\n\nTASK: {STUDIO_PROMPTS[choice]}"
                    result = call_llm(client, model, prompt, sys_prompt)
                    st.markdown(result)
                    st.download_button("⬇️ Download (.md)", result, file_name=f"{choice.lower()}.md")
        except Exception as e:
            st.error(f"Error: {e}")

# ---------------------------- Quiz & flashcards ---------------------------
with tab_quiz:
    col_q, col_f = st.columns(2)

    with col_q:
        st.subheader("Quiz")
        n_q = st.slider("Questions", 3, 15, 5)
        if st.button("Generate quiz", disabled=not ready):
            prompt = (
                f"SOURCES:\n{full_context()}\n\n"
                f"Create {n_q} multiple-choice questions. Return a JSON list of objects with keys: "
                "question, options (list of 4 strings), answer_index (0-3), explanation."
            )
            try:
                with st.spinner("Writing questions..."):
                    st.session_state.quiz = json.loads(call_llm(client, model, prompt, sys_prompt, json_mode=True))
            except Exception as e:
                st.error(f"Could not build quiz: {e}")

        quiz = st.session_state.quiz
        if quiz:
            with st.form("quiz_form"):
                picks = []
                for i, q in enumerate(quiz):
                    picks.append(st.radio(f"{i + 1}. {q['question']}", q["options"], index=None, key=f"q{i}"))
                submitted = st.form_submit_button("Check answers")
            if submitted:
                score = 0
                for i, q in enumerate(quiz):
                    correct = q["options"][q["answer_index"]]
                    if picks[i] == correct:
                        score += 1
                        st.success(f"{i + 1}. Correct")
                    else:
                        st.error(f"{i + 1}. Correct answer: {correct}")
                    st.caption(q.get("explanation", ""))
                st.metric("Score", f"{score}/{len(quiz)}")

    with col_f:
        st.subheader("Flashcards")
        n_f = st.slider("Cards", 5, 30, 10)
        if st.button("Generate flashcards", disabled=not ready):
            prompt = (
                f"SOURCES:\n{full_context()}\n\n"
                f"Create {n_f} flashcards. Return a JSON list of objects with keys: front, back."
            )
            try:
                with st.spinner("Making cards..."):
                    st.session_state.flashcards = json.loads(
                        call_llm(client, model, prompt, sys_prompt, json_mode=True)
                    )
            except Exception as e:
                st.error(f"Could not build flashcards: {e}")

        cards = st.session_state.flashcards
        if cards:
            for card in cards:
                with st.expander(card["front"]):
                    st.write(card["back"])
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["front", "back"])
            for card in cards:
                writer.writerow([card["front"], card["back"]])
            st.download_button("⬇️ Export for Anki (CSV)", buf.getvalue(), file_name="flashcards.csv")

# ---------------------------- Audio overview ------------------------------
with tab_audio:
    st.caption("A podcast-style discussion of your sources between two hosts.")
    want_mp3 = st.checkbox("Also generate MP3 (uses gTTS, needs internet)", value=False)
    if st.button("Generate audio overview", disabled=not ready):
        prompt = (
            f"SOURCES:\n{full_context()}\n\n"
            "Write a lively 2-host podcast script (Alex and Sam) explaining the key ideas. "
            "About 14-20 short turns. Return a JSON list of objects with keys: speaker, text."
        )
        try:
            with st.spinner("Writing script..."):
                st.session_state.audio_script = json.loads(
                    call_llm(client, model, prompt, sys_prompt, json_mode=True)
                )
            st.session_state.audio_bytes = None
            if want_mp3:
                from gtts import gTTS

                lang_codes = {
                    "English": "en", "Urdu": "ur", "Arabic": "ar",
                    "Hindi": "hi", "French": "fr", "Spanish": "es", "Pashto": "en",
                }
                lang = lang_codes.get(language, "en")
                audio = io.BytesIO()
                with st.spinner("Recording voices..."):
                    for turn in st.session_state.audio_script:
                        # different accents give the two hosts slightly different voices
                        tld = "com" if turn["speaker"].lower().startswith("a") else "co.uk"
                        gTTS(text=turn["text"], lang=lang, tld=tld).write_to_fp(audio)
                st.session_state.audio_bytes = audio.getvalue()
        except Exception as e:
            st.error(f"Error: {e}")

    if st.session_state.audio_script:
        for turn in st.session_state.audio_script:
            st.markdown(f"**{turn['speaker']}:** {turn['text']}")
    if st.session_state.audio_bytes:
        st.audio(st.session_state.audio_bytes, format="audio/mp3")
        st.download_button("⬇️ Download MP3", st.session_state.audio_bytes, file_name="overview.mp3")
