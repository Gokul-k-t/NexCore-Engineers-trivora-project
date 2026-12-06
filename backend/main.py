import io
import json
import os
import re
from datetime import datetime
from typing import List, Optional

from adaption import Adaption
from docx import Document as DocxDocument
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastembed import TextEmbedding
from pptx import Presentation
from pydantic import BaseModel
from pypdf import PdfReader
from supabase import create_client

load_dotenv()

# --- Clients & Models ---
supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
ai = Adaption()
MODEL_ID = "gemma-4-31b-it"
_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _embedder

app = FastAPI(title="Project Echo - Organizational Memory API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

META_STORE_PATH = os.path.join(os.path.dirname(__file__), "extra_metadata.json")

STOP_WORDS = {
    "the", "is", "at", "which", "on", "a", "an", "and", "or", "for", "to",
    "in", "of", "with", "how", "what", "why", "when", "where", "who", "did",
    "do", "does", "we", "our", "are", "was", "were", "be", "been", "this",
    "that", "it", "from", "by", "about", "can", "you", "me", "tell", "show",
}


# --- Local Metadata Sidecar (avoids needing Supabase schema changes) ---
def load_extra_meta() -> dict:
    if os.path.exists(META_STORE_PATH):
        try:
            with open(META_STORE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_extra_meta(doc_id: str, data: dict):
    store = load_extra_meta()
    store[str(doc_id)] = data
    with open(META_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)


def detect_file_type(filename: str) -> str:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "txt"
    mapping = {
        "pdf": "PDF",
        "docx": "Word",
        "doc": "Word",
        "pptx": "PowerPoint",
        "ppt": "PowerPoint",
        "txt": "Text",
        "md": "Markdown",
        "csv": "CSV",
        "json": "JSON",
    }
    return mapping.get(ext, ext.upper())


# --- Multi-Format Text Extraction ---
def extract_text(file_bytes: bytes, filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if lower.endswith(".docx"):
        doc = DocxDocument(io.BytesIO(file_bytes))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts)

    if lower.endswith(".pptx"):
        prs = Presentation(io.BytesIO(file_bytes))
        parts = []
        for idx, slide in enumerate(prs.slides, start=1):
            slide_texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_texts.append(shape.text.strip())
            if slide_texts:
                parts.append(f"[Slide {idx}]\n" + "\n".join(slide_texts))
        return "\n\n".join(parts)

    return file_bytes.decode("utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


chunks = chunk_text(text)
embeddings = [get_embedding(c) for c in chunks]


def extract_keywords(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9_-]{3,}", text.lower())
    seen = []
    for w in words:
        if w not in STOP_WORDS and w not in seen:
            seen.append(w)
    return seen[:8]


def extract_metadata_with_ai(text: str, filename: str) -> dict:
    prompt = f"""Analyze this organizational document ({filename}) and return ONLY a valid JSON object with these keys:
- "project_name": string (name of the project, or "General")
- "team_name": string (team or author name, or "Unknown")
- "doc_date": string in "YYYY-MM-DD" format (or null if not mentioned)
- "doc_type": one of "Decision", "Update", "Issue", "Lesson", "Solution", "Meeting transcript"
- "summary": 2-sentence summary of the document
- "key_decisions": list of strings (important decisions, bug fixes, or conclusions)

Document excerpt:
{text[:4000]}
"""
    res = ai.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    raw = res.choices[0].message.content
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except Exception:
        return {
            "project_name": "General",
            "team_name": "Unknown",
            "doc_date": None,
            "doc_type": "Update",
            "summary": "Document uploaded.",
            "key_decisions": [],
        }


def analyze_knowledge_evolution(new_doc_id: str, new_filename: str, new_meta: dict, new_text: str):
    query_text = f"{new_meta.get('summary', '')}\n{new_text[:1500]}"
    q_emb = get_embedding(query_text)

    matches = (
        supabase.rpc(
            "match_document_chunks",
            {
                "query_embedding": q_emb,
                "match_threshold": 0.42,
                "match_count": 6,
            },
        )
        .execute()
        .data
    )

    historical_matches = [m for m in matches if m["document_id"] != new_doc_id]
    if not historical_matches:
        return {
            "evolution_type": "new",
            "title": "New Standalone Knowledge Added",
            "explanation": f"{new_filename} introduces a new topic with no prior overlapping records in memory.",
            "related_files": [],
            "saved_insights": [],
        }

    seen_ids = set()
    hist_context = []
    related_files = []
    related_doc_id = None

    for m in historical_matches:
        if m["document_id"] not in seen_ids:
            seen_ids.add(m["document_id"])
            if not related_doc_id:
                related_doc_id = m["document_id"]
            meta = m.get("metadata", {})
            fname = meta.get("filename", "Unknown")
            related_files.append(fname)
            hist_context.append(
                f"[Doc: {fname} | Project: {meta.get('project_name')} | Date: {meta.get('doc_date')}]\n{m['content']}"
            )

    prompt = f"""You are Project Echo, an Organizational Memory AI. A team just added new knowledge:
New Document ({new_filename}, Project: {new_meta.get('project_name')}):
{new_text[:2000]}

Existing historical records in organizational memory:
{chr(10).join(hist_context)}

Analyze how this new document relates to existing memory. Choose ONE category:
- "conflict": Contradicts or reverses an older decision/policy.
- "update": Updates or supersedes an older record with newer details/status.
- "extension": Extends an existing project/topic with complementary details.
- "forgotten_knowledge": Connects a current issue/activity to a previously solved issue or lesson from another project.

Return ONLY valid JSON:
{{
  "found": true or false,
  "insight_type": "conflict" | "update" | "extension" | "forgotten_knowledge",
  "title": "Short headline (max 12 words)",
  "explanation": "2-3 sentences explaining specifically how the new info updates, extends, conflicts with, or connects to the historical record, citing both filenames."
}}
"""
    res = ai.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    raw = res.choices[0].message.content
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        insight = json.loads(match.group(0)) if match else {}
    except Exception:
        insight = {}

    saved_insights = []
    if insight.get("found"):
        saved = (
            supabase.table("proactive_insights")
            .insert(
                {
                    "insight_type": insight.get("insight_type", "extension"),
                    "source_doc_id": new_doc_id,
                    "related_doc_id": related_doc_id,
                    "title": insight.get("title", "Knowledge Evolution Detected"),
                    "explanation": insight.get("explanation", ""),
                }
            )
            .execute()
        )
        saved_insights = saved.data

    return {
        "evolution_type": insight.get("insight_type", "extension") if insight.get("found") else "new",
        "title": insight.get("title", "Added to Organizational Memory"),
        "explanation": insight.get("explanation", f"{new_filename} was indexed into memory."),
        "related_files": related_files,
        "saved_insights": saved_insights,
    }


def ingest_content_pipeline(
    text: str,
    filename: str,
    file_bytes: bytes,
    title: Optional[str] = None,
    override_project: Optional[str] = None,
    override_team: Optional[str] = None,
    doc_type: Optional[str] = None,
    doc_date: Optional[str] = None,
    access_roles: Optional[List[str]] = None,
    uploaded_by: str = "Alex Smith",
):
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from content.")

    storage_path = f"uploads/{filename}"
    supabase.storage.from_("echo-docs").upload(storage_path, file_bytes, {"upsert": "true"})
    file_url = supabase.storage.from_("echo-docs").get_public_url(storage_path)

    meta = extract_metadata_with_ai(text, filename)
    project_name = (override_project or meta.get("project_name") or "General").strip()
    team_name = (override_team or meta.get("team_name") or "Unknown").strip()
    final_date = doc_date or meta.get("doc_date") or datetime.now().strftime("%Y-%m-%d")
    final_type = doc_type or meta.get("doc_type") or "Update"
    final_title = (title or filename).strip()
    roles = access_roles or ["Everyone"]
    file_type = detect_file_type(filename)

    doc_res = (
        supabase.table("documents")
        .insert(
            {
                "filename": filename,
                "file_url": file_url,
                "project_name": project_name,
                "team_name": team_name,
                "doc_date": final_date,
                "summary": meta.get("summary", ""),
                "key_decisions": meta.get("key_decisions", []),
            }
        )
        .execute()
    )
    doc_id = doc_res.data[0]["id"]

    save_extra_meta(
        doc_id,
        {
            "title": final_title,
            "doc_type": final_type,
            "file_type": file_type,
            "access_roles": roles,
            "uploaded_by": uploaded_by,
            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    )

    chunks = chunk_text(text)
    embeddings = [e.tolist() for e in embedder.embed(chunks)]

    chunk_rows = [
        {
            "document_id": doc_id,
            "content": chunk,
            "metadata": {
                "filename": filename,
                "title": final_title,
                "file_url": file_url,
                "project_name": project_name,
                "team_name": team_name,
                "doc_date": final_date,
                "doc_type": final_type,
                "file_type": file_type,
                "access_roles": roles,
                "uploaded_by": uploaded_by,
            },
            "embedding": emb,
        }
        for chunk, emb in zip(chunks, embeddings)
    ]
    supabase.table("document_chunks").insert(chunk_rows).execute()

    evolution = analyze_knowledge_evolution(doc_id, filename, {**meta, "project_name": project_name}, text)

    return {
        "message": "Document ingested successfully",
        "document_id": doc_id,
        "filename": filename,
        "title": final_title,
        "file_type": file_type,
        "chunks_stored": len(chunk_rows),
        "metadata": {
            **meta,
            "project_name": project_name,
            "team_name": team_name,
            "doc_date": final_date,
            "doc_type": final_type,
            "access_roles": roles,
            "uploaded_by": uploaded_by,
        },
        "file_url": file_url,
        "evolution": evolution,
        "proactive_insights": evolution["saved_insights"],
    }


# --- API Endpoints ---
@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(os.path.dirname(__file__), "..", "index.html"))


@app.get("/health")
def health():
    return {"status": "Project Echo API is running"}


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    project_name: Optional[str] = Form(None),
    doc_type: Optional[str] = Form(None),
    doc_date: Optional[str] = Form(None),
    access_roles: Optional[str] = Form(None),
    uploaded_by: Optional[str] = Form("Alex Smith"),
):
    file_bytes = await file.read()
    text = extract_text(file_bytes, file.filename)
    roles = [r.strip() for r in access_roles.split(",") if r.strip()] if access_roles else ["Everyone"]
    return ingest_content_pipeline(
        text=text,
        filename=file.filename,
        file_bytes=file_bytes,
        title=title or file.filename,
        override_project=project_name,
        doc_type=doc_type,
        doc_date=doc_date,
        access_roles=roles,
        uploaded_by=uploaded_by or "Alex Smith",
    )


class TextFormRequest(BaseModel):
    title: str
    content: str
    project_name: Optional[str] = None
    team_name: Optional[str] = None
    doc_type: Optional[str] = "Meeting transcript"
    doc_date: Optional[str] = None
    access_roles: Optional[List[str]] = ["Everyone"]
    uploaded_by: Optional[str] = "Alex Smith"


@app.post("/ingest-text")
def ingest_text_form(req: TextFormRequest):
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", req.title.strip()) or "note"
    filename = f"{safe_name}.txt"
    full_text = (
        f"Title: {req.title}\n"
        f"Type: {req.doc_type}\n"
        f"Project: {req.project_name or 'General'}\n"
        f"Date: {req.doc_date or datetime.now().strftime('%Y-%m-%d')}\n\n"
        f"{req.content}"
    )
    return ingest_content_pipeline(
        text=full_text,
        filename=filename,
        file_bytes=full_text.encode("utf-8"),
        title=req.title,
        override_project=req.project_name,
        override_team=req.team_name,
        doc_type=req.doc_type,
        doc_date=req.doc_date,
        access_roles=req.access_roles or ["Everyone"],
        uploaded_by=req.uploaded_by or "Alex Smith",
    )


class QueryRequest(BaseModel):
    question: str
    chat_history: Optional[List[dict]] = []
    project_filter: Optional[str] = None
    min_confidence: Optional[float] = 0.0


@app.post("/query")
def query_memory(req: QueryRequest):
    thinking_steps = []
    keywords = extract_keywords(req.question)
    thinking_steps.append(
        f"1. Query Analysis: Extracted semantic intent + keywords [{', '.join(keywords) or 'general'}]."
    )

    q_embedding = get_embedding(req.question)
    sem_matches = (
        supabase.rpc(
            "match_document_chunks",
            {"query_embedding": q_embedding, "match_threshold": 0.25, "match_count": 12},
        )
        .execute()
        .data
        or []
    )

    candidates = {}
    for m in sem_matches:
        candidates[m["id"]] = {**m, "semantic_score": float(m["similarity"]), "keyword_hits": 0}

    if keywords:
        for kw in keywords[:4]:
            kw_res = (
                supabase.table("document_chunks")
                .select("id, document_id, content, metadata")
                .ilike("content", f"%{kw}%")
                .limit(6)
                .execute()
                .data
                or []
            )
            for row in kw_res:
                if row["id"] not in candidates:
                    candidates[row["id"]] = {**row, "semantic_score": 0.35, "keyword_hits": 0}

    scored = []
    for item in candidates.values():
        content_lower = item["content"].lower()
        hits = sum(1 for kw in keywords if kw in content_lower)
        kw_score = (hits / len(keywords)) if keywords else 0.0
        hybrid_score = round(0.70 * item["semantic_score"] + 0.30 * kw_score, 3)
        item["hybrid_score"] = hybrid_score
        item["match_mode"] = (
            "Semantic + Keyword" if (item["semantic_score"] >= 0.4 and hits > 0)
            else ("Keyword Match" if hits > 0 else "Semantic Match")
        )
        scored.append(item)

    thinking_steps.append(
        f"2. Hybrid Retrieval: Evaluated {len(scored)} candidate chunks across semantic meaning and keyword matches."
    )

    if req.project_filter and req.project_filter != "All":
        scored = [
            s for s in scored
            if (s.get("metadata", {}).get("project_name") or "").lower() == req.project_filter.lower()
        ]
        thinking_steps.append(f"3. Filtration: Filtered to project '{req.project_filter}' ({len(scored)} remaining).")
    else:
        thinking_steps.append("3. Filtration: Searching across all projects.")

    if req.min_confidence and req.min_confidence > 0:
        scored = [s for s in scored if s["hybrid_score"] >= req.min_confidence]
        thinking_steps.append(
            f"4. Confidence Threshold: Kept chunks ≥ {int(req.min_confidence * 100)}% ({len(scored)} remaining)."
        )

    scored.sort(key=lambda x: x["hybrid_score"], reverse=True)
    top_chunks = scored[:6]

    if not top_chunks:
        thinking_steps.append("5. Grounding Check: No chunks passed the retrieval filters.")
        return {
            "answer": "I couldn't find any matching records under your current filters.",
            "confidence_score": 0,
            "confidence_label": "Low",
            "sources": [],
            "thinking_steps": thinking_steps,
            "follow_up_questions": [
                "What documents are currently stored in the knowledge base?",
                "Show me recent decisions across all projects.",
            ],
        }

    top_scores = [c["hybrid_score"] for c in top_chunks[:3]]
    confidence_pct = min(99, int(round((sum(top_scores) / len(top_scores)) * 100)))
    confidence_label = "High" if confidence_pct >= 68 else ("Medium" if confidence_pct >= 48 else "Low")
    thinking_steps.append(f"5. Confidence Calibration: Top sources scored {confidence_pct}% ({confidence_label}).")

    context_parts, sources, seen_files = [], [], set()
    for m in top_chunks:
        meta = m.get("metadata", {})
        fname = meta.get("filename", "Unknown")
        context_parts.append(
            f"[Source: {fname} | Project: {meta.get('project_name')} | Date: {meta.get('doc_date')}]\n{m['content']}"
        )
        if fname not in seen_files:
            seen_files.add(fname)
            sources.append(
                {
                    "filename": fname,
                    "project_name": meta.get("project_name"),
                    "doc_date": meta.get("doc_date"),
                    "file_url": meta.get("file_url"),
                    "confidence": int(round(m["hybrid_score"] * 100)),
                    "match_mode": m["match_mode"],
                }
            )

    context = "\n\n---\n\n".join(context_parts)
    system_prompt = (
        "You are Project Echo, an Organizational Memory AI. "
        "Answer using ONLY the provided context and cite exact filenames. "
        "Return ONLY a valid JSON object with these exact keys:\n"
        '{"answer": "clear grounded answer citing filenames", '
        '"reasoning": "1-sentence note on how you synthesized the sources", '
        '"follow_up_questions": ["follow-up 1", "follow-up 2", "follow-up 3"]}'
    )

    messages = [{"role": "system", "content": system_prompt}]
    for turn in (req.chat_history or [])[-4:]:
        messages.append(turn)
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.question}"})

    res = ai.chat.completions.create(model=MODEL_ID, messages=messages, temperature=0.2)
    raw = res.choices[0].message.content
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        parsed = json.loads(match.group(0)) if match else {}
        answer_text = parsed.get("answer") or raw
        reasoning_note = parsed.get("reasoning")
        follow_ups = parsed.get("follow_up_questions") or []
    except Exception:
        answer_text, reasoning_note, follow_ups = raw, None, []

    if reasoning_note:
        thinking_steps.append(f"6. Synthesis: {reasoning_note}")

    return {
        "answer": answer_text,
        "confidence_score": confidence_pct,
        "confidence_label": confidence_label,
        "sources": sources,
        "thinking_steps": thinking_steps,
        "follow_up_questions": follow_ups[:3],
    }


def enrich_docs(docs: list) -> list:
    extra = load_extra_meta()
    enriched = []
    for d in docs:
        e = extra.get(str(d["id"]), {})
        enriched.append(
            {
                **d,
                "title": e.get("title") or d.get("filename"),
                "doc_type": e.get("doc_type") or ("Decision" if d.get("key_decisions") else "Update"),
                "file_type": e.get("file_type") or detect_file_type(d.get("filename", "")),
                "access_roles": e.get("access_roles") or ["Everyone"],
                "uploaded_by": e.get("uploaded_by") or d.get("team_name") or "Alex Smith",
                "uploaded_at": e.get("uploaded_at") or (d.get("created_at") or "")[:19].replace("T", " "),
            }
        )
    return enriched


@app.get("/documents")
def list_documents():
    res = supabase.table("documents").select("*").order("created_at", desc=True).execute()
    return enrich_docs(res.data or [])


@app.get("/insights")
def list_insights():
    res = supabase.table("proactive_insights").select("*").order("created_at", desc=True).execute()
    return res.data or []


@app.get("/analytics")
def get_analytics():
    docs = list_documents()
    insights = list_insights()
    chunks_res = supabase.table("document_chunks").select("id", count="exact").execute()
    chunk_count = chunks_res.count if chunks_res.count is not None else len(chunks_res.data or [])

    by_type = {}
    by_project = {}
    total_decisions = 0
    for d in docs:
        t = d.get("doc_type") or "Update"
        by_type[t] = by_type.get(t, 0) + 1
        p = d.get("project_name") or "General"
        by_project[p] = by_project.get(p, 0) + 1
        total_decisions += len(d.get("key_decisions") or [])

    conflicts = [i for i in insights if i.get("insight_type") == "conflict"]
    single_source_projects = [p for p, c in by_project.items() if c == 1]

    gaps = []
    if single_source_projects:
        gaps.append(f"Projects with only 1 source ({', '.join(single_source_projects[:3])}) are vulnerable to knowledge gaps.")
    if not any("policy" in (d.get("filename") or "").lower() for d in docs):
        gaps.append("No HR / Leave Policy document has been indexed yet.")
    if conflicts:
        gaps.append(f"{len(conflicts)} unresolved decision conflict(s) require team alignment.")

    actions = []
    if conflicts:
        actions.append(f"Review and resolve {len(conflicts)} open conflict(s) in Proactive Insights.")
    if single_source_projects:
        actions.append(f"Add supporting docs or post-mortems for {single_source_projects[0]}.")
    actions.append("Run Memory Evaluation to verify retrieval accuracy after new uploads.")

    return {
        "sources_count": len(docs),
        "knowledge_units": chunk_count,
        "decisions_count": total_decisions,
        "open_conflicts": len(conflicts),
        "by_type": by_type,
        "by_project": by_project,
        "information_gaps": gaps,
        "suggested_actions": actions,
    }


@app.post("/evaluate")
def run_memory_evaluation():
    test_cases = [
        {
            "question": "How did we fix Redis connection timeouts?",
            "expected_keywords": ["async", "pool", "max_connections", "redis"],
            "should_find": True,
        },
        {
            "question": "What is our authentication policy for internal microservices?",
            "expected_keywords": ["jwt", "postgresql", "session", "auth"],
            "should_find": True,
        },
        {
            "question": "What bug is the Phoenix Analytics team facing?",
            "expected_keywords": ["phoenix", "timeout", "redis", "200"],
            "should_find": True,
        },
        {
            "question": "What is our company's Mars colonization budget for 2035?",
            "expected_keywords": [],
            "should_find": False,
        },
    ]

    results = []
    passed = 0
    total_conf = 0

    for tc in test_cases:
        res = query_memory(QueryRequest(question=tc["question"], min_confidence=0.35))
        ans_lower = (res.get("answer") or "").lower()
        conf = res.get("confidence_score", 0)
        sources = res.get("sources", [])

        if tc["should_find"]:
            kw_hit = any(k in ans_lower for k in tc["expected_keywords"])
            has_source = len(sources) > 0
            ok = kw_hit and has_source
            reason = "Grounded with verified source" if ok else "Missing expected facts or source citation"
        else:
            ok = len(sources) == 0 or "couldn't find" in ans_lower or "does not contain" in ans_lower
            reason = "Correctly refused hallucination" if ok else "Potential hallucination detected"

        if ok:
            passed += 1
        total_conf += conf
        results.append(
            {
                "question": tc["question"],
                "passed": ok,
                "confidence": conf,
                "sources_used": [s["filename"] for s in sources],
                "reason": reason,
                "answer_preview": (res.get("answer") or "")[:180],
            }
        )

    accuracy = int(round((passed / len(test_cases)) * 100))
    avg_conf = int(round(total_conf / len(test_cases)))

    return {
        "accuracy_pct": accuracy,
        "passed": passed,
        "total": len(test_cases),
        "avg_confidence": avg_conf,
        "results": results,
    }