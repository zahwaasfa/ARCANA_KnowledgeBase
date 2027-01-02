"""FastAPI KB: Graph RAG and vector-only RAG query endpoints over Neo4j."""
from __future__ import annotations
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import re
import threading
import time
import uuid
import traceback
import os
from fastapi import FastAPI, HTTPException, Depends, Security, File, Form, Query, UploadFile, Path as ApiPath
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from kb import rag, retrieval, search
from kb.config import S
from kb.db import DB
from kb import document_manager as documents

state: dict = {}
_query_log_lock = threading.Lock()


def get_db() -> DB:
    if "db" not in state:
        state["db"] = DB()
    return state["db"]


@asynccontextmanager
async def lifespan(app):
    yield
    if "db" in state:
        state["db"].close()

app = FastAPI(title="ARCANA Knowledge Base API", version="1.2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(S.cors_origins), allow_credentials=False,
                   allow_methods=["GET", "POST", "PUT", "DELETE"],
                   allow_headers=["Authorization", "X-API-Key", "Content-Type"])


api_key_header = APIKeyHeader(
    name="X-API-Key",
    scheme_name="ApiKeyAuth",
    description="Masukkan API key tanpa awalan Bearer.",
    auto_error=False,
)


def require_api_key(x_api_key: str | None = Security(api_key_header)):
    if S.api_auth_required and (not S.api_key or x_api_key != S.api_key):
        raise HTTPException(401, detail={"status": "UNAUTHORIZED", "message": "API key tidak valid atau tidak tersedia."},
                            headers={"WWW-Authenticate": "ApiKey"})


class QueryReq(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(5, ge=1, le=15)
    document_id: str | None = Field(None, min_length=1, max_length=200)
    mode: str = Field("hybrid", pattern="^(hybrid|graph|vector)$",
                      description="Internal retrieval mode; public answer requests use Hybrid Graph + Vector.")
    context_doc_ids: list[str] = Field(default_factory=list, max_length=5)
    include_graph: bool = True
    debug: bool = False
    # Opsional (eksperimen terkontrol). None = perilaku sistem aktual.
    neighbor_window: int | None = Field(None, ge=0, le=3)
    context_chars: int | None = Field(None, ge=500, le=60000)

class AskReq(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1000,
        description="Pertanyaan dalam bahasa alami. Panjang 3–1.000 karakter.",
        examples=[
            "Apa saja faktor keberhasilan pencapaian kinerja Indeks Kualitas Pengelolaan Pembiayaan Pembangunan Nasional tahun 2025 pada Laporan Kinerja Kementerian PPN/Bappenas?"
        ],
    )
    top_k: int = Field(
        5, ge=1, le=15,
        description="Jumlah evidence yang diminta dari retrieval. Rentang 1–15; default 5. Hasil aktual dapat lebih sedikit jika evidence yang sesuai terbatas.",
        examples=[5],
    )
    mode: str = Field(
        "hybrid", pattern="^(hybrid|graph|vector)$",
        description=(
            "Mode retrieval: 'hybrid' (default) menggabungkan retrieval graf dan vektor dengan prioritas graf; "
            "'graph' hanya memakai retrieval graf; 'vector' hanya memakai retrieval vektor. "
            "Pada pertanyaan struktural yang cocok dengan bagian dokumen, retrieval vektor dapat dilewati sesuai konfigurasi."
        ),
        examples=["hybrid"],
    )
    document_id: str | None = Field(
        None, min_length=1, max_length=200,
        description=(
            "Opsional. Membatasi pencarian ke satu dokumen dengan ID persis, misalnya DOC-041, NT-001, "
            "atau DOC-API-A1B2C3D4E5F6. Jika diisi, parameter ini menjadi batas dokumen tunggal; "
            "context_doc_ids tidak digunakan sebagai batas tambahan."
        ),
        examples=["DOC-041"],
    )
    context_doc_ids: list[str] = Field(
        default_factory=list, max_length=5,
        description=(
            "Opsional, maksimal 5 ID dokumen untuk konteks pertanyaan lanjutan. Ini bukan filter multi-dokumen umum; "
            "retriever memakainya saat pertanyaan dikenali sebagai follow-up atau perlu konteks. "
            "Diabaikan sebagai batas pencarian jika document_id diisi."
        ),
        examples=[[]],
    )
    context_chars: int | None = Field(
        None, ge=500, le=60000,
        description=(
            "Batas maksimum panjang konteks evidence yang dikirim ke model generatif, dalam karakter (bukan token). "
            "Rentang 500–60.000; null menggunakan konfigurasi sistem."
        ),
        examples=[12000],
    )


class FeedbackReq(BaseModel):
    question_id: str = Field(min_length=1, max_length=200, description="ID pertanyaan; wajib.", examples=["Q001"])
    answer_id: str | None = Field(None, max_length=200, description="ID jawaban jika tersedia; opsional.")
    rating: int = Field(
        ge=1, le=5,
        description="Penilaian wajib pada skala 1–5; 1 berarti sangat tidak membantu dan 5 sangat membantu.",
        examples=[5],
    )
    comment: str | None = Field(None, max_length=2000, description="Komentar tambahan, maksimal 2.000 karakter.")
    question: str | None = Field(None, max_length=1000, description="Salinan pertanyaan untuk konteks; opsional.")
    answer: str | None = Field(None, max_length=5000, description="Salinan jawaban untuk konteks; opsional.")


class ApiError(BaseModel):
    status: str
    message: str


class ApiErrorEnvelope(BaseModel):
    detail: ApiError | list[dict] | str


class FeedbackResp(BaseModel):
    status: str
    feedback_id: str
    submitted_at: str


class QuestionsResp(BaseModel):
    status: str
    questions: list[dict]


class EntitiesResp(BaseModel):
    status: str
    entities: list[dict]


class EntityDocument(BaseModel):
    doc_id: str
    title: str
    year: str | None = None
    tags: list[str] = Field(default_factory=list)
    partners: list[dict] = Field(default_factory=list)
    refs: list[dict] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    doc_id: str = Field(description="ID dokumen untuk operasi detail, update, dan delete.", examples=["DOC-041"])
    title: str = Field(description="Judul dokumen.")
    corpus: str | None = Field(None, description="Ruang koleksi dokumen, misalnya bappenas.")
    domain: str | None = None
    file_name: str | None = None
    file_type: str | None = None
    output_type: str | None = None
    knowledge_type: str | None = None
    description: str | None = None
    benefit: str | None = None
    classification: str | None = None
    access_rights: str | None = None
    document_url: str | None = None
    year: str | None = None
    category: str | None = None
    subcategory: str | None = None
    publish_date: str | None = None
    ingest_status: str | None = None
    ingest_chunk_count: int | None = None
    ingest_updated_at: str | None = None
    chunks: int = 0
    embedded_chunks: int = 0


class DocumentListResp(BaseModel):
    status: str
    documents: list[DocumentSummary]


class DocumentResp(BaseModel):
    status: str
    document: DocumentSummary


class DocumentDeleteResp(BaseModel):
    status: str
    doc_id: str
    file_deleted: bool = Field(description="True jika berkas fisik yang dikelola endpoint ini ikut dihapus.")


class HealthResp(BaseModel):
    status: str
    neo4j: str
    vector: dict
    llm: str
    apoc: str | None = None
    vector_rag: dict = Field(default_factory=dict)
    documents: dict = Field(default_factory=dict)
    nodes: dict = Field(default_factory=dict)
    indexes_online: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    source_id: str | None = None
    n: int | None = None
    prompt_n: int | None = None
    doc_id: str
    title: str
    chunk_id: str
    chunk_ids: list[str] = Field(default_factory=list)
    breadcrumb: str | None = None
    page: int | None = None
    url: str | None = None
    snippet: str = ""
    score: float | None = None
    rerank_score: float | None = None
    query_coverage: float | None = None
    metadata_coverage: float | None = None
    section: str | None = None
    section_title: str | None = None
    section_path: str | None = None
    paragraph_index: int | None = None
    source_reference: str | None = None
    file_name: str | None = None
    retrieval_methods: list[str] = Field(default_factory=list)
    retrieval_scores: dict = Field(default_factory=dict)
    graph_paths: list[dict] = Field(default_factory=list)


class QueryResp(BaseModel):
    answer: str
    source: str
    retrieval_mode: str = "graph"
    confidence_score: float | None = None
    confidence_method: str = ""
    latency_ms: float = 0.0
    evaluation_run_id: str = ""
    matched_question: dict | None = None
    citations: list[Citation]
    entities: list[EntityDocument] = Field(default_factory=list)
    related_documents: list[dict] = []
    answer_mode: str = "llm"
    extractive_answer: str | None = None
    graph: dict = {"nodes": [], "edges": []}
    evidence: list[dict] = Field(default_factory=list)
    plan: dict = Field(default_factory=dict)
    context_doc_ids: list[str] = Field(default_factory=list)
    retrieval: dict = Field(default_factory=dict)
    timings_ms: dict = Field(default_factory=dict)
    validation: dict = Field(default_factory=dict)
    status: str = ""
    generation: dict = Field(default_factory=dict)
    debug: dict | None = None


@app.get(
    "/kb/health", response_model=HealthResp, tags=["System"], summary="Periksa status layanan",
    responses={503: {"model": ApiErrorEnvelope}},
)
def health():
    try:
        db = get_db()
        counts = {r["l"]: r["n"] for r in db.read("MATCH (n) UNWIND labels(n) AS l RETURN l, count(*) AS n")}
        try:
            apoc = db.read("RETURN apoc.version() AS v")[0]["v"]
        except Exception:
            apoc = None
        idx = [r["name"] for r in db.read("SHOW INDEXES YIELD name, state WHERE state = 'ONLINE' RETURN name")]
        embedded = db.read("MATCH (c:Chunk) WHERE c.embedding IS NOT NULL RETURN count(c) AS n")[0]["n"]
        document_rows = db.read("""
            MATCH (d:Document)
            OPTIONAL MATCH (c:Chunk {doc_id:d.doc_id})
            RETURN d.doc_id AS document_id, d.title AS title,
                   d.ingest_status AS ingest_status,
                   count(DISTINCT c.chunk_id) AS chunks,
                   count(DISTINCT CASE WHEN c.embedding IS NOT NULL THEN c.chunk_id END) AS embedded_chunks
            ORDER BY title
        """)
        return {"status": "ok", "neo4j": "connected", "apoc": apoc, "llm": f"groq:{S.groq_model}" if rag.available() else "nonaktif",
                "vector": {"provider": "neo4j_vector_index", "configured": S.embeddings, "index_online": "chunk_embedding" in idx,
                           "embedded_chunks": embedded, "available": S.embeddings and "chunk_embedding" in idx and embedded > 0},
                "vector_rag": {"configured": S.embeddings, "index_online": "chunk_embedding" in idx, "embedded_chunks": embedded},
                "documents": {"total": counts.get("Document", 0), "items": document_rows},
                "nodes": counts, "indexes_online": idx}
    except Exception as e:
        raise HTTPException(503, detail={"status": "UNAVAILABLE", "message": rag.mask_secrets(f"neo4j tidak tersedia: {e}")[:300]})


@app.post(
    "/kb/ask", response_model=QueryResp, tags=["Knowledge Query"],
    summary="Ask",
    responses={
        401: {"model": ApiErrorEnvelope, "description": "X-API-Key tidak ada atau tidak valid saat autentikasi diwajibkan."},
        422: {"description": "Body JSON atau nilai parameter tidak valid."},
        503: {"model": ApiErrorEnvelope, "description": "Retrieval atau layanan pendukung tidak tersedia."},
    },
)
def ask(req: AskReq, _auth=Depends(require_api_key)):
    return _query(QueryReq(question=req.question, top_k=req.top_k,
                           document_id=req.document_id, context_doc_ids=req.context_doc_ids,
                           mode=req.mode, context_chars=req.context_chars), hybrid=req.mode == "hybrid")


@app.get(
    "/kb/questions", response_model=QuestionsResp, tags=["Catalog"],
    summary="Questions",
    responses={401: {"model": ApiErrorEnvelope}, 503: {"model": ApiErrorEnvelope}},
)
def questions(
    limit: int = Query(100, ge=1, le=500, description="Jumlah maksimum pertanyaan yang dikembalikan (1–500). Default 100.", examples=[20]),
    _auth=Depends(require_api_key),
):
    try:
        rows = get_db().read("MATCH (q:Question) RETURN q.question_id AS question_id, q.text AS question, q.category AS category, q.status AS status ORDER BY q.text LIMIT $limit", limit=limit)
        return {"status": "success", "questions": rows}
    except Exception as exc:
        raise HTTPException(503, detail={"status": "UNAVAILABLE", "message": rag.mask_secrets(str(exc))[:300]})


@app.get(
    "/kb/entities", response_model=EntitiesResp, tags=["Catalog"],
    summary="Entities",
    responses={401: {"model": ApiErrorEnvelope}, 503: {"model": ApiErrorEnvelope}},
)
def entities(
    limit: int = Query(100, ge=1, le=500, description="Jumlah maksimum dokumen yang dikembalikan (1–500). Default 100.", examples=[20]),
    _auth=Depends(require_api_key),
):
    try:
        rows = get_db().read("MATCH (d:Document) OPTIONAL MATCH (d)-[:TAGGED_WITH]->(t:Tag) WITH d, collect(DISTINCT t.name) AS tags RETURN d.doc_id AS doc_id, d.title AS title, d.year AS year, d.category AS category, d.subcategory AS subcategory, tags ORDER BY d.title LIMIT $limit", limit=limit)
        return {"status": "success", "entities": rows}
    except Exception as exc:
        raise HTTPException(503, detail={"status": "UNAVAILABLE", "message": rag.mask_secrets(str(exc))[:300]})


@app.post(
    "/kb/feedback", response_model=FeedbackResp, tags=["Feedback"],
    summary="Feedback",
    responses={
        401: {"model": ApiErrorEnvelope, "description": "X-API-Key tidak ada atau tidak valid saat autentikasi diwajibkan."},
        422: {"description": "Body JSON tidak valid; rating harus berada pada rentang 1–5."},
        503: {"model": ApiErrorEnvelope, "description": "Umpan balik gagal disimpan."},
    },
)
def feedback(req: FeedbackReq, _auth=Depends(require_api_key)):
    submitted = datetime.now(timezone.utc).isoformat()
    feedback_id = str(uuid.uuid4())
    record = {"feedback_id": feedback_id, "question_id": req.question_id, "answer_id": req.answer_id,
              "rating": req.rating, "comment": req.comment, "question": req.question, "answer": req.answer,
              "submitted_at": submitted}
    try:
        S.reports_dir.mkdir(parents=True, exist_ok=True)
        path = S.reports_dir / "feedback.jsonl"
        with _query_log_lock, path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"status": "success", "feedback_id": feedback_id, "submitted_at": submitted}
    except Exception as exc:
        raise HTTPException(503, detail={"status": "PERSISTENCE_ERROR", "message": rag.mask_secrets(str(exc))[:300]})


def _graph(cites: list[dict], ents: list[dict]) -> dict:
    nodes, edges = {}, []

    def n(i, label, kind):
        nodes.setdefault(i, {"id": i, "label": label[:60], "type": kind})

    def e(a, b, rel):
        edges.append({"source": a, "target": b, "rel": rel})
    for c in cites:
        n(c["chunk_id"], (c.get("breadcrumb") or c["chunk_id"]).split(" > ")[-1], "Chunk")
        n(c["doc_id"], c["title"], "Document"); e(c["doc_id"], c["chunk_id"], "CONTAINS_CHUNK")
    for x in ents:
        if x["doc_id"] not in nodes:
            continue
        for key, kind, rel in (("unit", "UnitKerja", "PRODUCED_BY"), ("division", "UnitKerja", "UNDER_DIVISION"), ("category", "Category", "IN_CATEGORY")):
            if x.get(key):
                n(f"{kind}:{x[key]}", x[key], kind); e(x["doc_id"], f"{kind}:{x[key]}", rel)
        for t in x["tags"]:
            n(f"Tag:{t}", t, "Tag"); e(x["doc_id"], f"Tag:{t}", "TAGGED_WITH")
    return {"nodes": list(nodes.values()), "edges": edges}


def _record_query(db: DB, record: dict) -> None:
    try:
        S.reports_dir.mkdir(parents=True, exist_ok=True)
        log_path = S.reports_dir / "query_runs.jsonl"
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _query_log_lock, log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(line + "\n")
    except Exception as exc:
        print(f"[warn] Gagal mencatat query ke JSONL: {exc}", flush=True)


NOT_FOUND_TEXT = "Informasi tersebut belum ditemukan dalam sumber yang diperiksa."
EMPTY_CONTEXT_TEXT = "Tidak ada chunk yang dapat dijadikan konteks untuk pertanyaan ini, sehingga LLM tidak dipanggil."
LLM_FAIL_TEXT = ("Jawaban belum dapat dibuat karena kegagalan teknis pada layanan LLM (kategori: {cat}"
                 "{http}). Ini bukan berarti informasi tidak ada pada dokumen; silakan coba lagi.")


def _query(req: QueryReq, hybrid: bool = False):
    started = time.perf_counter()
    db = get_db()
    # ---- 1. Retrieval (kegagalan dilaporkan sebagai RETRIEVAL_ERROR, bukan "tidak ditemukan") ----
    try:
        if hybrid:
            res = retrieval.answer_hybrid(db, req.question, top_k=req.top_k, corpus=None,
                                          document_id=req.document_id, context_doc_ids=req.context_doc_ids,
                                          neighbor_window=req.neighbor_window)
            ids = list(dict.fromkeys(c["doc_id"] for c in res["citations"]))
            ents = search.doc_entities(db, ids) if ids else []
            rel = []
        elif req.mode == "vector":
            res = retrieval.answer_vector_only(db, req.question, req.top_k, corpus=None,
                                               document_id=req.document_id, context_doc_ids=req.context_doc_ids)
            ents, rel = [], []
        else:
            res = retrieval.answer(db, req.question, req.top_k, corpus=None,
                                   document_id=req.document_id, context_doc_ids=req.context_doc_ids,
                                   neighbor_window=req.neighbor_window)
            ids = list(dict.fromkeys(c["doc_id"] for c in res["citations"]))
            ents = search.doc_entities(db, ids) if ids else []
            want_related = "terkait" in res.get("plan", {}).get("intents", [])
            rel = search.related_docs(db, ids[0], 5, None) if ids and want_related else []
    except Exception as e:  # noqa: BLE001
        print(f"RETRIEVAL ERROR:\n{traceback.format_exc()}", flush=True)
        raise HTTPException(503, detail={"status": "RETRIEVAL_ERROR", "message": rag.mask_secrets(f"{type(e).__name__}: {e}")[:500]})
    retrieval_ms = round((time.perf_counter() - started) * 1000, 2)
    candidates = list(res.get("evidence", []))          # chunk hasil retrieval + ranking (sebelum seleksi konteks)
    candidate_citations = list(res.get("citations", []))

    # ---- 2. Generasi: SATU panggilan Groq; prompt final dicatat dari objek yang sama ----
    gen_started = time.perf_counter()
    gen = rag.generate(req.question, candidates, max_context_chars=req.context_chars)
    generation_ms = round((time.perf_counter() - gen_started) * 1000, 2)
    sent = gen["context_sent"]
    validation: dict = {}
    citations: list[dict] = []
    citation_map: dict = {}
    raw_answer = gen.get("answer")

    if gen["status"] == "skipped_no_evidence":
        status, answer, answer_mode = "NOT_FOUND", NOT_FOUND_TEXT, "no_evidence"
    elif gen["status"] == "disabled":
        status, answer, answer_mode = "LLM_ERROR", "Generasi LLM dinonaktifkan (USE_LLM/GROQ_API_KEY).", "llm_disabled"
    elif gen["status"] == "failed":
        status, answer, answer_mode = gen["eval_status"], LLM_FAIL_TEXT.format(
            cat=gen["error_category"], http=f", HTTP {gen['http_status']}" if gen.get("http_status") else ""), "llm_failed"
    else:
        validation = rag.validate_answer(raw_answer, sent)
        status = rag.eval_status_for(raw_answer, validation)
        answer, citations, citation_map = rag.finalize_citations(raw_answer, sent)
        answer_mode = "llm"
        if status == "NOT_FOUND" and not answer.strip():
            answer = NOT_FOUND_TEXT

    # The model may cite prompt slots such as [2]..[5], while the delivered
    # answer and citation list are intentionally renumbered from [1]. Keep both
    # mappings explicit so Swagger's validation numbers match the visible answer.
    if citations:
        validation["prompt_cited_numbers"] = list(validation.get("cited_numbers", []))
        validation["cited_numbers"] = [int(c.get("n")) for c in citations if c.get("n") is not None]
        validation["citation_number_mapping"] = {
            str(c.get("n")): c.get("prompt_n") for c in citations
            if c.get("n") is not None and c.get("prompt_n") is not None
        }
    validation.update({
        "citation_structure": ("passed" if citations and not validation.get("invalid_markers") else
                               "invalid_markers" if validation.get("invalid_markers") else "no_cited_claims"),
        "generation": {"generated": "generated", "failed": "llm_failed"}.get(gen["status"], gen["status"]),
        "answer_relevance": "not_automatically_checked",
    })
    confidence, confidence_method = (rag.assess_confidence(req.question, raw_answer, sent)
                                     if raw_answer and sent else (None, "answer_not_generated"))
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    run_id = str(uuid.uuid4())
    generation = {
        "status": gen["status"], "eval_status": status, "model": gen["model"], "attempts": gen["attempts"],
        "attempt_count": len(gen["attempts"]), "error_category": gen["error_category"],
        "error_message": gen["error_message"], "http_status": gen["http_status"],
        "context_chunks_sent": len(sent), "context_chars_sent": (gen.get("prompt") or {}).get("context_chars", 0),
        "llm_calls_made": len(gen["attempts"]),
    }
    # Evidence keeps its prompt numbering (n); map it explicitly to the renumbered final citations so the
    # delivered [1..k] never silently points at a different chunk than evidence[n].
    final_by_prompt = {c.get("prompt_n"): c.get("n") for c in citations}
    evidence_out = [{**e, "prompt_n": e.get("n"), "citation_n": final_by_prompt.get(e.get("n")),
                     "cited": e.get("n") in final_by_prompt} for e in sent]
    res.update(answer=answer, answer_mode=answer_mode, extractive_answer=None, citations=citations,
               evidence=evidence_out, status=status, generation=generation, validation=validation,
               corpus=None, retrieval_mode="hybrid" if hybrid else req.mode, confidence_score=confidence,
               confidence_method=confidence_method, latency_ms=latency_ms, evaluation_run_id=run_id,
               entities=ents, related_documents=rel,
               graph=_graph(citations, ents) if (hybrid or req.mode == "graph") and req.include_graph else {"nodes": [], "edges": []})
    res["retrieval"] = ({**res.get("retrieval", {}),
        "vector_results": sum("vector" in c.get("retrieval_methods", []) for c in candidate_citations),
        "graph_results": sum(any(m.startswith("graph") for m in c.get("retrieval_methods", [])) for c in candidate_citations),
        "selected_chunks": len(sent), "candidate_count": len(candidate_citations),
        "candidate_chunks": [{"rank": rank, "chunk_id": c.get("chunk_id"), "doc_id": c.get("doc_id"),
                              "file_name": c.get("file_name"), "score": c.get("score"),
                              "retrieval_methods": c.get("retrieval_methods"), "snippet": c.get("snippet")}
                             for rank, c in enumerate(candidate_citations, start=1)],
        "llm_generation_attempted": gen["status"] in ("generated", "failed"),
        "context_chunk_ids": [e.get("chunk_id") for e in sent],
    } if hybrid else {
        "vector_results": sum("vector" in c.get("retrieval_methods", []) for c in candidate_citations),
        "graph_results": sum(any(m.startswith("graph") for m in c.get("retrieval_methods", [])) for c in candidate_citations),
        "selected_chunks": len(sent), "candidate_count": len(candidate_citations),
        "candidate_chunks": [{"rank": rank, "chunk_id": c.get("chunk_id"), "doc_id": c.get("doc_id"),
                              "file_name": c.get("file_name"), "score": c.get("score"),
                              "retrieval_methods": c.get("retrieval_methods"), "snippet": c.get("snippet")}
                             for rank, c in enumerate(candidate_citations, start=1)],
        "llm_generation_attempted": gen["status"] in ("generated", "failed"),
        "context_chunk_ids": [e.get("chunk_id") for e in sent],
    })
    res["timings_ms"] = {"retrieval": retrieval_ms, "generation": generation_ms,
                         "total": round((time.perf_counter() - started) * 1000, 2)}
    # Snapshot tahap-tahap pipeline. Disimpan selalu di log; dikirim ke klien bila debug=true.
    debug_info = {
        "question": req.question, "retrieval_mode": req.mode, "retrieval_trace": res.get("plan", {}).get("trace", []),
        "stage_1_retrieved_chunks": [{"chunk_id": c.get("chunk_id"), "doc_id": c.get("doc_id"), "score": c.get("score"),
                                      "methods": c.get("retrieval_methods")} for c in candidate_citations],
        "stage_2_chunks_selected_for_context": [e.get("chunk_id") for e in sent],
        "stage_3_4_final_prompt_sent_to_llm": gen.get("prompt"),   # system/user prompt + konteks final (kredensial disamarkan)
        "context_sent_to_llm": [{"n": e["n"], "orig_n": e.get("orig_n"), "chunk_id": e.get("chunk_id"), "doc_id": e.get("doc_id"),
                                 "file_name": e.get("file_name"), "title": e.get("title"), "section": e.get("section"),
                                 "retrieval_methods": e.get("retrieval_methods"), "retrieval_scores": e.get("retrieval_scores"),
                                 "text": e.get("text"), "neighbors": e.get("neighbors", [])} for e in sent],
        "stage_5_llm_raw_answer": raw_answer, "stage_6_final_answer": answer, "citation_map_prompt_to_final": citation_map,
        "generation": generation, "timings_ms": res["timings_ms"],
    }
    res["debug"] = debug_info if req.debug else None
    _record_query(db, {
        "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(), "question": req.question,
        "answer": answer, "status": status, "corpus": None, "mode": req.mode, "answer_mode": answer_mode,
        "confidence_score": confidence, "confidence_method": confidence_method, "latency_ms": latency_ms,
        "citations": citations, "retrieval": res["retrieval"], "validation": validation,
        "selected_chunk_ids": [c.get("chunk_id") for c in citations], "debug": debug_info,
        "timings_ms": res["timings_ms"],
    })
    return res


def _document_error(exc: documents.DocumentError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail={"status": "DOCUMENT_ERROR", "message": str(exc)})


async def _read_document_file(upload: UploadFile) -> bytes:
    try:
        content = await upload.read(documents.MAX_DOCUMENT_BYTES + 1)
    finally:
        await upload.close()
    if len(content) > documents.MAX_DOCUMENT_BYTES:
        raise HTTPException(413, detail={"status": "DOCUMENT_TOO_LARGE", "message": "Ukuran file maksimal 50 MB."})
    return content


@app.post(
    "/kb/documents", status_code=201, response_model=DocumentResp, tags=["Documents"],
    summary="Create Document",
    responses={
        201: {"description": "Dokumen berhasil dibuat dan diproses."},
        401: {"model": ApiErrorEnvelope, "description": "X-API-Key tidak ada atau tidak valid saat autentikasi diwajibkan."},
        413: {"model": ApiErrorEnvelope, "description": "Ukuran konten melebihi 50 MB."},
        422: {"model": ApiErrorEnvelope, "description": "Input tidak valid, file dan text dikirim sekaligus, atau ingestion gagal memproses konten."},
        503: {"model": ApiErrorEnvelope, "description": "Neo4j atau proses ingestion tidak tersedia."},
    },
)
async def create_document(
    title: str = Form(..., min_length=1, max_length=1000),
    file: UploadFile | None = File(None),
    text: str | None = Form(None),
    metadata_json: str | None = Form(
        None,
        examples=['{"year":"2026","category":"Perencanaan","tags":["Bappenas"]}'],
    ),
    _auth=Depends(require_api_key),
):
    try:
        if file is not None and text is not None:
            raise documents.DocumentInvalid("Pilih salah satu: unggah file atau isi teks.")
        metadata_payload = documents.parse_metadata(metadata_json)
        if file is not None:
            original_name = file.filename or ""
            content = await _read_document_file(file)
        elif text is not None:
            original_name = "document.txt"
            content = text.encode("utf-8")
            if len(content) > documents.MAX_DOCUMENT_BYTES:
                raise documents.DocumentTooLarge("Ukuran teks maksimal 50 MB.")
        else:
            raise documents.DocumentInvalid("Sertakan file dokumen atau isi teks.")
        return await run_in_threadpool(
            documents.create_document, get_db(), title.strip(), original_name, content, metadata_payload,
        )
    except documents.DocumentError as exc:
        raise _document_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, detail={"status": "DOCUMENT_INGESTION_ERROR", "message": "Dokumen gagal diproses."}) from exc


@app.get(
    "/kb/documents", response_model=DocumentListResp, tags=["Documents"],
    summary="List Documents",
    responses={401: {"model": ApiErrorEnvelope}, 503: {"model": ApiErrorEnvelope}},
)
def list_documents(
    limit: int = Query(100, ge=1, le=500, description="Jumlah maksimum dokumen per halaman (1–500). Default 100.", examples=[20]),
    offset: int = Query(0, ge=0, description="Jumlah dokumen yang dilewati sebelum halaman ini. Default 0.", examples=[0]),
    corpus: str | None = Query(None, max_length=100, examples=["bappenas"]),
    _auth=Depends(require_api_key),
):
    try:
        return {"status": "success", "documents": documents.list_documents(get_db(), limit, offset, corpus)}
    except Exception as exc:  # noqa: BLE001
        print(f"[DOCUMENT_LIST_ERROR] {type(exc).__name__}: {rag.mask_secrets(str(exc))[:500]}", flush=True)
        raise HTTPException(503, detail={"status": "DOCUMENT_LIST_ERROR", "message": "Daftar dokumen tidak dapat diambil."}) from exc


@app.get(
    "/kb/documents/{doc_id}", response_model=DocumentResp, tags=["Documents"],
    summary="Get Document",
    responses={401: {"model": ApiErrorEnvelope}, 404: {"model": ApiErrorEnvelope}, 503: {"model": ApiErrorEnvelope}},
)
def get_document(
    doc_id: str = ApiPath(..., examples=["DOC-041"]),
    _auth=Depends(require_api_key),
):
    try:
        return {"status": "success", "document": documents.get_document(get_db(), doc_id)}
    except documents.DocumentError as exc:
        raise _document_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, detail={"status": "DOCUMENT_READ_ERROR", "message": "Dokumen tidak dapat diambil."}) from exc


@app.put(
    "/kb/documents/{doc_id}", response_model=DocumentResp, tags=["Documents"],
    summary="Update Document",
    responses={
        401: {"model": ApiErrorEnvelope}, 404: {"model": ApiErrorEnvelope, "description": "Dokumen tidak ditemukan."},
        413: {"model": ApiErrorEnvelope, "description": "Ukuran konten melebihi 50 MB."},
        422: {"model": ApiErrorEnvelope, "description": "Tidak ada field perubahan, input konflik, atau konten tidak valid."},
        503: {"model": ApiErrorEnvelope, "description": "Neo4j atau proses ingestion tidak tersedia."},
    },
)
async def update_document(
    doc_id: str = ApiPath(..., examples=["DOC-041"]),
    title: str | None = Form(None, max_length=1000, examples=["Judul dokumen yang diperbarui"]),
    file: UploadFile | None = File(None),
    text: str | None = Form(None),
    metadata_json: str | None = Form(
        None,
        examples=['{"year":"2026","category":"Perencanaan"}'],
    ),
    _auth=Depends(require_api_key),
):
    try:
        if file is not None and text is not None:
            raise documents.DocumentInvalid("Pilih salah satu: unggah file atau isi teks.")
        metadata_payload = documents.parse_metadata(metadata_json) if metadata_json is not None else None
        if file is not None:
            content = await _read_document_file(file)
            original_name = file.filename or ""
        elif text is not None:
            content = text.encode("utf-8")
            original_name = "document.txt"
            if len(content) > documents.MAX_DOCUMENT_BYTES:
                raise documents.DocumentTooLarge("Ukuran teks maksimal 50 MB.")
        else:
            content = None
            original_name = None
        return await run_in_threadpool(
            documents.update_document, get_db(), doc_id, title, original_name, content, metadata_payload,
        )
    except documents.DocumentError as exc:
        raise _document_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, detail={"status": "DOCUMENT_INGESTION_ERROR", "message": "Dokumen gagal diperbarui."}) from exc


@app.delete(
    "/kb/documents/{doc_id}", response_model=DocumentDeleteResp, tags=["Documents"],
    summary="Delete Document",
    responses={401: {"model": ApiErrorEnvelope}, 404: {"model": ApiErrorEnvelope, "description": "Dokumen tidak ditemukan."}, 503: {"model": ApiErrorEnvelope, "description": "Penghapusan gagal."}},
)
def delete_document(
    doc_id: str = ApiPath(..., examples=["DOC-041"]),
    _auth=Depends(require_api_key),
):
    try:
        return documents.delete_document(get_db(), doc_id)
    except documents.DocumentError as exc:
        raise _document_error(exc) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, detail={"status": "DOCUMENT_DELETE_ERROR", "message": "Dokumen tidak dapat dihapus."}) from exc


@app.get(
    "/", tags=["System"], summary="Info layanan",
)
def root():
    return {"service": "ARCANA KB API", "docs": "/docs", "health": "/kb/health"}
