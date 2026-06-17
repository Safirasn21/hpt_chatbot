from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path
import json
import logging
import os
import re
import time
import threading
import uuid
from typing import Optional

import anthropic
import PyPDF2
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_PATH = BASE_DIR.parent / "frontend" / "index.html"
PDF_PATH = BASE_DIR / "hpt_3.pdf"
ENV_PATH = BASE_DIR / ".env"

DEFAULT_MODEL = "claude-3-5-sonnet-20241022"
DEFAULT_API_URL = "https://api.anthropic.com/v1/messages"
MAX_CONTEXT_CHUNKS = 4
MIN_CONTEXT_SCORE = 0.18
MAX_QUESTION_LENGTH = 1000
CLAUDE_TIMEOUT_SECONDS = 30
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 120
MAX_ANSWER_CHARS = 900
MAX_SESSION_HISTORY_MESSAGES = 10
STREAM_CHUNK_SIZE = 32
STREAM_FALLBACK_DELAY_SECONDS = 0.02
OUT_OF_SCOPE_MESSAGE = "pertanyaan diluar jangkauan"

STOP_WORDS = {
    "dan", "di", "ke", "dari", "yang", "ini", "itu", "dengan", "untuk",
    "pada", "adalah", "dalam", "akan", "tidak", "ada", "juga", "atau",
    "saya", "kami", "kita", "anda", "dia", "mereka", "sudah", "belum",
    "bisa", "dapat", "telah", "lebih", "sangat", "oleh", "sebagai",
    "secara", "seperti", "antara", "tentang", "setelah", "sebelum",
    "karena", "jika", "kalau", "maka", "ketika", "serta", "hingga",
    "lain", "semua", "hal", "apa", "bagaimana", "kenapa", "mengapa",
    "dimana", "kapan", "siapa", "apakah", "tolong", "jelaskan",
    "sebutkan", "ceritakan", "mohon", "brainly", "sejarah", "pengertian",
    "buat", "bikin", "cara", "membuat", "memasak", "resep",
}


class BackendError(Exception):
    """Base error for user-friendly backend problems."""


class ContextUnavailableError(BackendError):
    """Raised when no useful context can be found."""


class ClaudeUnavailableError(BackendError):
    """Raised when Claude cannot be called."""


@dataclass(frozen=True)
class ChunkRecord:
    text: str
    counts: Counter[str]
    norm: float
    index: int


@dataclass
class ChatMessage:
    role: str
    text: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


@dataclass
class ChatSession:
    id: str
    title: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    messages: list[ChatMessage] = field(default_factory=list)


SESSION_STORE: dict[str, ChatSession] = {}
SESSION_LOCK = threading.Lock()


def load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file(ENV_PATH)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
ANTHROPIC_API_URL = os.getenv("ANTHROPIC_API_URL", DEFAULT_API_URL).strip() or DEFAULT_API_URL

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_pdf_text(pdf_path: Path) -> str:
    if not pdf_path.exists():
        raise FileNotFoundError(f"File PDF tidak ditemukan: {pdf_path}")

    text_parts: list[str] = []
    with pdf_path.open("rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(page_text)

    text = "\n".join(text_parts).strip()
    if not text:
        raise ValueError("Teks PDF kosong atau gagal diekstrak.")
    return text


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size harus lebih besar dari overlap.")

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_length:
            break
        start = max(0, end - overlap)

    return chunks


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def build_chunk_index(chunks: list[str]) -> list[ChunkRecord]:
    indexed_chunks: list[ChunkRecord] = []
    for index, chunk in enumerate(chunks):
        counts = Counter(tokenize(chunk))
        norm = sqrt(sum(weight * weight for weight in counts.values())) or 1.0
        indexed_chunks.append(ChunkRecord(text=chunk, counts=counts, norm=norm, index=index))
    return indexed_chunks


def cosine_similarity(query_counts: Counter[str], chunk_counts: Counter[str], chunk_norm: float) -> float:
    if not query_counts or not chunk_counts:
        return 0.0

    query_norm = sqrt(sum(weight * weight for weight in query_counts.values())) or 1.0
    dot_product = sum(query_counts[token] * chunk_counts.get(token, 0) for token in query_counts)
    return dot_product / (query_norm * chunk_norm)


@dataclass
class KnowledgeBase:
    chunks: list[ChunkRecord]
    load_error: Optional[str] = None

    def relevant_chunks(self, question: str, limit: int = MAX_CONTEXT_CHUNKS) -> list[tuple[float, ChunkRecord]]:
        query_counts = Counter(tokenize(question))
        scored: list[tuple[float, ChunkRecord]] = []

        for chunk in self.chunks:
            score = cosine_similarity(query_counts, chunk.counts, chunk.norm)
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:limit]

    def context_for_question(self, question: str, session_history: list[ChatMessage] | None = None) -> list[str]:
        history_text = " ".join(
            message.text for message in (session_history or [])[-4:] if message.role == "user"
        )
        query_text = f"{question} {history_text}".strip()
        scored = self.relevant_chunks(query_text)
        if not scored:
            return []

        if scored[0][0] < MIN_CONTEXT_SCORE:
            return []

        return [chunk.text for _, chunk in scored]

    def best_score(self, question: str, session_history: list[ChatMessage] | None = None) -> float:
        history_text = " ".join(
            message.text for message in (session_history or [])[-4:] if message.role == "user"
        )
        query_text = f"{question} {history_text}".strip()
        scored = self.relevant_chunks(query_text, limit=1)
        return scored[0][0] if scored else 0.0


def get_meaningful_tokens(text: str) -> set[str]:
    """Get tokens that are meaningful (not stop words, length > 2)."""
    tokens = tokenize(text)
    return {t for t in tokens if len(t) > 2 and t not in STOP_WORDS}


def is_out_of_scope(question: str, session_messages: list[ChatMessage] | None = None) -> bool:
    # 1. Check best cosine similarity score with higher threshold
    best_score = KNOWLEDGE_BASE.best_score(question, session_messages)
    if best_score < MIN_CONTEXT_SCORE:
        return True

    # 2. Get meaningful query tokens (excluding stop words)
    query_tokens = get_meaningful_tokens(question)
    if not query_tokens:
        return True

    # 3. Check overlap with PDF tokens
    overlap = len(query_tokens & PDF_TOKEN_SET)
    if overlap < 3:
        return True

    # 4. Calculate what percentage of meaningful query tokens exist in PDF
    overlap_ratio = overlap / len(query_tokens)
    if overlap_ratio < 0.25:
        return True

    return False


def build_knowledge_base() -> KnowledgeBase:
    try:
        pdf_text = load_pdf_text(PDF_PATH)
        chunks = split_text(pdf_text)
        return KnowledgeBase(chunks=build_chunk_index(chunks))
    except Exception as exc:
        logger.exception("Failed to initialize PDF knowledge base")
        return KnowledgeBase(chunks=[], load_error=str(exc))


KNOWLEDGE_BASE = build_knowledge_base()


def load_pdf_tokens() -> set[str]:
    """Build a set of all meaningful tokens found in the PDF."""
    pdf_tokens = set()
    for chunk in KNOWLEDGE_BASE.chunks:
        for token, count in chunk.counts.items():
            if len(token) > 2 and token not in STOP_WORDS and count > 0:
                pdf_tokens.add(token)
    return pdf_tokens


PDF_TOKEN_SET = load_pdf_tokens()


def load_frontend_html() -> str:
    if FRONTEND_PATH.exists():
        return FRONTEND_PATH.read_text(encoding="utf-8")
    return "<h1>Frontend tidak ditemukan</h1>"


def build_context_block(context_chunks: list[str]) -> str:
    numbered = []
    for idx, chunk in enumerate(context_chunks, start=1):
        cleaned = " ".join(chunk.split())
        numbered.append(f"[{idx}] {cleaned}")
    return "\n\n".join(numbered)


def normalize_answer(answer: str) -> str:
    cleaned = " ".join(answer.split()).strip()
    cleaned = re.sub(
        r"^(jawaban|intinya|singkatnya|berdasarkan konteks(?: di atas)?):\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    if len(cleaned) > MAX_ANSWER_CHARS:
        cleaned = cleaned[:MAX_ANSWER_CHARS].rsplit(" ", 1)[0].rstrip(".,;:-")
    return cleaned


def format_chatbot_answer(answer: str) -> str:
    return normalize_answer(answer)


def summarize_context_chunks(context_chunks: list[str], max_chars: int = 320) -> str:
    if not context_chunks:
        return ""

    first_chunk = " ".join(context_chunks[0].split())
    second_chunk = " ".join(context_chunks[1].split()) if len(context_chunks) > 1 else ""

    summary_parts = []
    for chunk in (first_chunk, second_chunk):
        if chunk:
            summary_parts.append(chunk[: max_chars // 2].rstrip())

    summary = " ".join(summary_parts).strip()
    if len(summary) > max_chars:
        summary = summary[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:-")
    return summary


def pick_best_sentence(question: str, context_chunks: list[str]) -> str:
    question_tokens = set(tokenize(question))
    best_sentence = ""
    best_score = 0

    if "akidah" in question_tokens:
        preferred_patterns = [
            r"akidah yang benar[^.?!]*[.?!]",
            r"akidah islam[^.?!]*[.?!]",
            r"pokok-pokok kepercayaan yang benar[^.?!]*[.?!]",
            r"dibawa oleh semua para nabi[^.?!]*[.?!]",
        ]
        for chunk in context_chunks:
            cleaned_chunk = " ".join(chunk.split())
            for pattern in preferred_patterns:
                match = re.search(pattern, cleaned_chunk, flags=re.IGNORECASE)
                if match:
                    return match.group(0).strip().rstrip(".,;:-")

    for chunk in context_chunks:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", chunk)
        for sentence in sentences:
            cleaned = " ".join(sentence.split()).strip()
            if len(cleaned) < 20:
                continue

            sentence_tokens = set(tokenize(cleaned))
            score = len(question_tokens & sentence_tokens)
            if score > best_score:
                best_score = score
                best_sentence = cleaned

    return best_sentence


def build_fallback_answer(question: str, context_chunks: list[str]) -> str:
    if not context_chunks:
        return (
            OUT_OF_SCOPE_MESSAGE
        )

    summary = pick_best_sentence(question, context_chunks)
    if not summary:
        summary = summarize_context_chunks(context_chunks)
    if not summary:
        summary = "Dokumen memuat pembahasan yang relevan dengan pertanyaan ini."

    summary = normalize_answer(summary)
    if summary and summary[0] in ")]}.,;:-":
        summary = summary.lstrip(")]}.,;:- ")

    return f"Intinya, {summary}"


def build_system_prompt() -> str:
    return (
        "Kamu adalah asisten tanya-jawab untuk dokumen HPT Jilid 3. "
        "Jawab hanya menggunakan konteks yang diberikan. "
        "Jika konteks tidak cukup, katakan dengan jujur bahwa informasinya belum tersedia di dokumen. "
        "Jangan mengarang jawaban. "
        "Gunakan bahasa Indonesia yang natural, singkat, dan enak dibaca seperti chatbot. "
        "Maksimal 2-4 kalimat."
    )


def build_user_prompt(question: str, context_chunks: list[str]) -> str:
    context_block = build_context_block(context_chunks)
    return (
        f"Konteks relevan dari dokumen:\n{context_block}\n\n"
        f"Pertanyaan user: {question}\n\n"
        "Berikan jawaban singkat, jelas, dan hanya dari konteks di atas."
    )


def stream_text_chunks(text: str, chunk_size: int = STREAM_CHUNK_SIZE):
    cleaned = normalize_answer(text)
    if not cleaned:
        return

    buffer = ""
    for word in cleaned.split():
        next_buffer = f"{buffer} {word}".strip()
        if len(next_buffer) > chunk_size and buffer:
            yield buffer + " "
            buffer = word
        else:
            buffer = next_buffer

    if buffer:
        yield buffer


def json_line(payload: dict[str, object]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def build_session_title(question: str) -> str:
    words = [word for word in re.split(r"\s+", question.strip()) if word]
    if not words:
        return "Percakapan baru"
    title = " ".join(words[:6])
    if len(words) > 6:
        title += "…"
    return title


def get_or_create_session(session_id: Optional[str], question: str = "") -> ChatSession:
    with SESSION_LOCK:
        if session_id and session_id in SESSION_STORE:
            session = SESSION_STORE[session_id]
        else:
            session_id = session_id or uuid.uuid4().hex[:12]
            session = ChatSession(id=session_id, title=build_session_title(question) if question else "Percakapan baru")
            SESSION_STORE[session_id] = session
        return session


def list_sessions() -> list[dict[str, object]]:
    with SESSION_LOCK:
        sessions = sorted(SESSION_STORE.values(), key=lambda item: item.updated_at, reverse=True)
        return [
            {
                "id": session.id,
                "title": session.title,
                "created_at": session.created_at,
                "updated_at": session.updated_at,
                "message_count": len(session.messages),
            }
            for session in sessions
        ]


def append_session_message(session_id: str, role: str, text: str) -> None:
    with SESSION_LOCK:
        session = SESSION_STORE.setdefault(session_id, ChatSession(id=session_id, title="Percakapan baru"))
        session.messages.append(ChatMessage(role=role, text=text))
        session.updated_at = now_iso()
        if role == "user" and len(session.messages) == 1:
            session.title = build_session_title(text)
        elif role == "user" and session.title == "Percakapan baru":
            session.title = build_session_title(text)
        elif role == "assistant" and session.title == "Percakapan baru" and session.messages:
            first_user = next((msg.text for msg in session.messages if msg.role == "user"), "")
            if first_user:
                session.title = build_session_title(first_user)

        if len(session.messages) > 40:
            session.messages = session.messages[-40:]


def get_session_messages(session_id: str) -> list[ChatMessage]:
    with SESSION_LOCK:
        session = SESSION_STORE.get(session_id)
        if not session:
            return []
        return list(session.messages)


def build_model_messages(question: str, history: list[ChatMessage], context_chunks: list[str]) -> list[dict[str, str]]:
    model_messages = [
        {"role": msg.role, "content": msg.text}
        for msg in history[-MAX_SESSION_HISTORY_MESSAGES:]
        if msg.role in {"user", "assistant"}
    ]
    model_messages.append(
        {
            "role": "user",
            "content": build_user_prompt(question, context_chunks),
        }
    )
    return model_messages


def create_claude_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key=ANTHROPIC_API_KEY,
        base_url=ANTHROPIC_API_URL,
        timeout=CLAUDE_TIMEOUT_SECONDS,
    )


def generate_answer(question: str, session_messages: list[ChatMessage]) -> tuple[str, bool, int, str]:
    if is_out_of_scope(question, session_messages):
        return OUT_OF_SCOPE_MESSAGE, False, 0, ""

    context_chunks = KNOWLEDGE_BASE.context_for_question(question, session_messages)
    if not context_chunks:
        return OUT_OF_SCOPE_MESSAGE, False, 0, ""

    if not ANTHROPIC_API_KEY:
        return build_fallback_answer(question, context_chunks), False, len(context_chunks), (
            "ANTHROPIC_API_KEY belum diisi di backend/.env. Claude tidak dipanggil agar backend tetap aman."
        )

    model_messages = build_model_messages(question, session_messages, context_chunks)
    system_prompt = build_system_prompt()

    try:
        client = create_claude_client()
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=500,
            system=system_prompt,
            messages=model_messages,
        )
    except anthropic.AuthenticationError as exc:
        raise ClaudeUnavailableError("ANTHROPIC_API_KEY tidak valid.") from exc
    except anthropic.RateLimitError as exc:
        raise ClaudeUnavailableError("Claude sedang dibatasi rate limit. Coba lagi sebentar lagi.") from exc
    except anthropic.APIStatusError as exc:
        raise ClaudeUnavailableError(
            f"Claude API mengembalikan status {exc.status_code}. {str(exc) or 'Tidak ada detail tambahan.'}"
        ) from exc
    except anthropic.APITimeoutError as exc:
        raise ClaudeUnavailableError("Permintaan ke Claude melebihi batas waktu.") from exc
    except Exception as exc:
        raise ClaudeUnavailableError(f"Claude gagal dipanggil: {exc}") from exc

    answer_parts = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            answer_parts.append(getattr(block, "text", ""))

    answer = format_chatbot_answer("".join(answer_parts).strip())
    if not answer:
        raise ClaudeUnavailableError("Claude merespons tanpa teks jawaban.")

    return answer, True, len(context_chunks), ""


def stream_chat_events(session_id: str, question: str):
    session = get_or_create_session(session_id, question)
    history = get_session_messages(session.id)
    append_session_message(session.id, "user", question)
    if len(history) == 0:
        # keep the session title derived from the first question quickly
        with SESSION_LOCK:
            SESSION_STORE[session.id].title = build_session_title(question)

    if is_out_of_scope(question, history):
        yield json_line({"type": "meta", "session_id": session.id, "context_count": 0, "used_claude": False})
        for chunk in stream_text_chunks(OUT_OF_SCOPE_MESSAGE):
            yield json_line({"type": "delta", "text": chunk})
            time.sleep(STREAM_FALLBACK_DELAY_SECONDS)
        append_session_message(session.id, "assistant", OUT_OF_SCOPE_MESSAGE)
        yield json_line({
            "type": "final",
            "session_id": session.id,
            "answer": OUT_OF_SCOPE_MESSAGE,
            "used_claude": False,
            "context_count": 0,
            "warning": "",
        })
        return

    context_chunks = KNOWLEDGE_BASE.context_for_question(question, history)
    used_claude = False
    warning = ""
    answer_text = ""
    context_count = len(context_chunks)

    yield json_line({"type": "meta", "session_id": session.id, "context_count": context_count, "used_claude": False})

    try:
        if not context_chunks:
            answer_text = OUT_OF_SCOPE_MESSAGE
            warning = ""
        elif not ANTHROPIC_API_KEY:
            answer_text = build_fallback_answer(question, context_chunks)
            warning = "ANTHROPIC_API_KEY belum diisi di backend/.env. Claude tidak dipanggil agar backend tetap aman."
        else:
            model_messages = build_model_messages(question, history, context_chunks)
            client = create_claude_client()
            answer_parts: list[str] = []
            with client.messages.stream(
                model=ANTHROPIC_MODEL,
                max_tokens=500,
                system=build_system_prompt(),
                messages=model_messages,
            ) as stream:
                for delta in stream.text_stream:
                    if delta:
                        answer_parts.append(delta)
                        yield json_line({"type": "delta", "text": delta})

            answer_text = format_chatbot_answer("".join(answer_parts).strip())
            if not answer_text:
                answer_text = build_fallback_answer(question, context_chunks)
                warning = "Claude merespons tanpa teks jawaban."
            else:
                used_claude = True
    except anthropic.AuthenticationError:
        answer_text = build_fallback_answer(question, context_chunks)
        warning = "ANTHROPIC_API_KEY tidak valid."
    except anthropic.RateLimitError:
        answer_text = build_fallback_answer(question, context_chunks)
        warning = "Claude sedang dibatasi rate limit. Coba lagi sebentar lagi."
    except anthropic.APITimeoutError:
        answer_text = build_fallback_answer(question, context_chunks)
        warning = "Permintaan ke Claude melebihi batas waktu."
    except anthropic.APIStatusError as exc:
        answer_text = build_fallback_answer(question, context_chunks)
        warning = f"Claude API mengembalikan status {exc.status_code}."
    except ClaudeUnavailableError as exc:
        answer_text = build_fallback_answer(question, context_chunks)
        warning = str(exc)
    except Exception as exc:
        logger.exception("Unexpected streaming error")
        answer_text = "Terjadi gangguan internal, tetapi backend tetap aktif. Silakan coba lagi beberapa saat."
        warning = str(exc)

    if answer_text:
        # stream fallback text in chunks if Claude wasn't used, so the UI still feels alive.
        if not used_claude:
            streamed = []
            for chunk in stream_text_chunks(answer_text):
                streamed.append(chunk)
                yield json_line({"type": "delta", "text": chunk})
                time.sleep(STREAM_FALLBACK_DELAY_SECONDS)
            answer_text = "".join(streamed).strip() or answer_text
        else:
            # for Claude we already streamed the deltas, but if the stream was empty, send the final text once.
            if not answer_text:
                yield json_line({"type": "delta", "text": answer_text})

    append_session_message(session.id, "assistant", answer_text)
    yield json_line(
        {
            "type": "final",
            "session_id": session.id,
            "answer": answer_text,
            "used_claude": used_claude,
            "context_count": context_count,
            "warning": warning,
        }
    )


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ANTHROPIC_API_KEY:
        logger.warning("ANTHROPIC_API_KEY belum diisi di backend/.env. Claude akan memakai fallback.")
    elif not ANTHROPIC_API_KEY.startswith("sk-ant-"):
        logger.warning("ANTHROPIC_API_KEY terdeteksi, tetapi formatnya terlihat tidak biasa.")

    if KNOWLEDGE_BASE.load_error:
        logger.warning("Knowledge base PDF gagal dimuat: %s", KNOWLEDGE_BASE.load_error)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def read_root() -> str:
    return load_frontend_html()


@app.get("/health")
def health_check() -> dict[str, object]:
    return {
        "status": "ok",
        "pdf_loaded": bool(KNOWLEDGE_BASE.chunks),
        "pdf_error": KNOWLEDGE_BASE.load_error,
        "claude_configured": bool(ANTHROPIC_API_KEY),
        "session_count": len(list_sessions()),
    }


@app.get("/sessions")
def get_sessions() -> dict[str, object]:
    return {"sessions": list_sessions()}


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, object]:
    session = get_or_create_session(request.session_id, request.question)
    history = get_session_messages(session.id)
    append_session_message(session.id, "user", request.question)

    try:
        answer, used_claude, context_count, warning = generate_answer(request.question, history)
    except ClaudeUnavailableError as exc:
        context_chunks = KNOWLEDGE_BASE.context_for_question(request.question, history)
        answer = OUT_OF_SCOPE_MESSAGE if is_out_of_scope(request.question, history) else build_fallback_answer(request.question, context_chunks)
        used_claude = False
        context_count = len(context_chunks)
        warning = str(exc)
    except Exception as exc:
        logger.exception("Unexpected backend error")
        context_chunks = KNOWLEDGE_BASE.context_for_question(request.question, history)
        answer = "Terjadi gangguan internal, tetapi backend tetap aktif. Silakan coba lagi beberapa saat."
        used_claude = False
        context_count = len(context_chunks)
        warning = str(exc)

    append_session_message(session.id, "assistant", answer)
    return {
        "session_id": session.id,
        "answer": answer,
        "used_claude": used_claude,
        "context_count": context_count,
        "warning": warning,
    }


class AuthRequest(BaseModel):
    email: str
    password: str


# Dummy buat login
DEMO_EMAIL = "admin@hpt.com"
DEMO_PASSWORD = "admin123"


@app.post("/auth/login")
def auth_login(request: AuthRequest) -> dict[str, object]:
    if request.email == DEMO_EMAIL and request.password == DEMO_PASSWORD:
        return {"success": True, "email": request.email, "name": "Admin"}
    return {"success": False, "detail": "Email atau password salah."}


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    session_id = request.session_id or uuid.uuid4().hex[:12]
    return StreamingResponse(
        stream_chat_events(session_id, request.question),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
