"""CRUD dokumen API dan ingestion sinkron ke Neo4j."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import extract, ingest, metadata
from .config import S
from .db import DB

MAX_DOCUMENT_BYTES = 50 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md"}
DOCUMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")
API_UPLOAD_DIR = S.docs_dir / ".api_uploads"


class DocumentError(Exception):
    status_code = 400


class DocumentNotFound(DocumentError):
    status_code = 404


class DocumentInvalid(DocumentError):
    status_code = 422


class DocumentTooLarge(DocumentError):
    status_code = 413


class DocumentStorageError(DocumentError):
    status_code = 503


_METADATA_KEYS = {
    "description", "benefit", "year", "category", "unit_kerja", "tags",
    "document_url", "publish_date", "output_type", "knowledge_type",
    "classification", "access_rights", "business_process", "references",
    "partners", "locations", "extra",
}
_PUBLIC_PROPERTIES = (
    "doc_id", "title", "corpus", "domain", "file_name", "file_type",
    "output_type", "knowledge_type", "description", "benefit", "classification",
    "access_rights", "document_url", "year", "category", "subcategory",
    "publish_date", "ingest_status", "ingest_chunk_count", "ingest_updated_at",
    "api_original_file_name",
)


def _safe_json_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_safe_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _safe_json_value(item) for key, item in value.items()}
    raise DocumentInvalid("Metadata hanya boleh berisi nilai JSON sederhana.")


def parse_metadata(raw: str | None) -> dict[str, Any] | None:
    if raw is None or not raw.strip():
        return None
    if len(raw.encode("utf-8")) > 20_000:
        raise DocumentInvalid("Metadata maksimal 20 KB.")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise DocumentInvalid("metadata_json harus berupa objek JSON yang valid.") from exc
    if not isinstance(data, dict):
        raise DocumentInvalid("metadata_json harus berupa objek JSON.")
    unknown = set(data) - _METADATA_KEYS
    if unknown:
        raise DocumentInvalid("Field metadata tidak dikenal: " + ", ".join(sorted(unknown)))
    return _safe_json_value(data)


def _as_text(value: Any, field: str, max_length: int = 10_000) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        if not all(isinstance(item, (str, int, float)) for item in value):
            raise DocumentInvalid(f"Metadata {field} harus berupa teks atau daftar teks.")
        result = "\n".join(str(item) for item in value)
    elif isinstance(value, (str, int, float)):
        result = str(value)
    else:
        raise DocumentInvalid(f"Metadata {field} harus berupa teks atau daftar teks.")
    if len(result) > max_length:
        raise DocumentInvalid(f"Metadata {field} melebihi batas panjang.")
    return result.strip()


def _row_from_metadata(title: str, file_name: str, data: dict[str, Any]) -> dict[str, Any]:
    refs = data.get("references", [])
    if not isinstance(refs, list) or not all(isinstance(item, str) for item in refs):
        raise DocumentInvalid("Metadata references harus berupa daftar teks.")

    partners = data.get("partners", [])
    if not isinstance(partners, list):
        raise DocumentInvalid("Metadata partners harus berupa daftar objek.")
    partner_lines = []
    for item in partners:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise DocumentInvalid("Setiap partner harus memiliki field name.")
        label = item.get("label", "Eksternal")
        if not isinstance(label, str):
            raise DocumentInvalid("Field partner label harus berupa teks.")
        partner_lines.append(f"{label}: {item['name']}")

    return {
        "Judul": title,
        "Nama File": file_name,
        "Jenis Output": _as_text(data.get("output_type"), "output_type", 200),
        "Jenis Pengetahuan": _as_text(data.get("knowledge_type"), "knowledge_type", 200),
        "Deskripsi": _as_text(data.get("description"), "description"),
        "Manfaat": _as_text(data.get("benefit"), "benefit"),
        "Klasifikasi": _as_text(data.get("classification"), "classification", 200),
        "Hak Akses Dokumen": _as_text(data.get("access_rights"), "access_rights", 200),
        "Dokumen Pengetahuan": _as_text(data.get("document_url"), "document_url", 2000),
        "Tanggal Publikasi": _as_text(data.get("publish_date"), "publish_date", 100),
        "Tahun Penyusunan": _as_text(data.get("year"), "year", 4),
        "Bidang Kategori": _as_text(data.get("category"), "category", 500),
        "Unit Kerja": _as_text(data.get("unit_kerja"), "unit_kerja", 500),
        "Tag": _as_text(data.get("tags"), "tags", 5000),
        "Bisnis Proses": _as_text(data.get("business_process"), "business_process", 10_000),
        "Referensi yang Digunakan": "\n".join(refs),
        "Mitra (Unit Kerja/Instansi Lain)": "\n".join(partner_lines),
    }


def _build_document(doc_id: str, title: str, file_name: str, data: dict[str, Any],
                    existing: dict[str, Any] | None = None) -> dict[str, Any]:
    if not DOCUMENT_ID_RE.fullmatch(doc_id):
        raise DocumentInvalid("doc_id hanya boleh berisi huruf, angka, titik, garis bawah, dan tanda hubung.")
    if not title or len(title) > 1000:
        raise DocumentInvalid("title wajib diisi dan maksimal 1.000 karakter.")
    row = _row_from_metadata(title, file_name, data)
    doc = metadata.normalise(row, 1)
    doc["doc_id"] = doc_id
    doc["corpus"] = (existing or {}).get("corpus") or "bappenas"
    doc["domain"] = (existing or {}).get("domain") or "bappenas"
    if "locations" in data:
        locations = data["locations"]
        if not isinstance(locations, list) or not all(isinstance(item, str) for item in locations):
            raise DocumentInvalid("Metadata locations harus berupa daftar teks.")
        doc["locations"] = locations
    if isinstance(data.get("extra"), dict):
        extra = _safe_json_value(data["extra"])
        if not all(
            isinstance(value, (str, int, float, bool)) or value is None
            or (isinstance(value, list) and all(isinstance(item, (str, int, float, bool)) or item is None for item in value))
            for value in extra.values()
        ):
            raise DocumentInvalid("Metadata extra hanya boleh berisi nilai sederhana yang didukung Neo4j.")
        doc["extra"] = extra
    return doc


def _check_upload(original_name: str, content: bytes) -> str:
    if not original_name or Path(original_name).name != original_name or "\x00" in original_name:
        raise DocumentInvalid("Nama file tidak valid.")
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise DocumentInvalid("Format yang didukung: PDF, DOCX, PPTX, XLSX, CSV, TXT, dan MD.")
    if not content:
        raise DocumentInvalid("File kosong tidak dapat diproses.")
    if len(content) > MAX_DOCUMENT_BYTES:
        raise DocumentTooLarge("Ukuran file maksimal 50 MB.")
    return suffix


def _upload_hash(content: bytes, title: str, data: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(content)
    digest.update(title.encode("utf-8"))
    digest.update(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _query_document(db: DB, doc_id: str) -> dict[str, Any] | None:
    rows = db.read("MATCH (d:Document {doc_id:$doc_id}) RETURN properties(d) AS p", doc_id=doc_id)
    return rows[0]["p"] if rows else None


def _public(p: dict[str, Any], chunks: int = 0, embedded_chunks: int = 0) -> dict[str, Any]:
    result = {key: p.get(key) for key in _PUBLIC_PROPERTIES if key in p}
    if p.get("publish_date") is not None:
        result["publish_date"] = str(p["publish_date"])
    if p.get("ingest_updated_at") is not None:
        result["ingest_updated_at"] = str(p["ingest_updated_at"])
    result["file_name"] = p.get("api_original_file_name") or p.get("file_name")
    result["chunks"] = chunks
    result["embedded_chunks"] = embedded_chunks
    return result


def list_documents(db: DB, limit: int = 100, offset: int = 0,
                   corpus: str | None = None) -> list[dict[str, Any]]:
    rows = db.read("""
        MATCH (d:Document)
        WHERE $corpus IS NULL OR d.corpus=$corpus
        WITH d
        ORDER BY d.title
        SKIP $offset LIMIT $limit
        OPTIONAL MATCH (c:Chunk {doc_id:d.doc_id})
        WITH properties(d) AS p,
             d.title AS title,
             count(DISTINCT c) AS chunks,
             count(DISTINCT CASE WHEN c.embedding IS NOT NULL THEN c.chunk_id END) AS embedded_chunks
        ORDER BY title
        RETURN p, chunks, embedded_chunks
    """, corpus=corpus, offset=offset, limit=limit)
    return [_public(row["p"], row["chunks"], row["embedded_chunks"]) for row in rows]


def get_document(db: DB, doc_id: str) -> dict[str, Any]:
    rows = db.read("""
        MATCH (d:Document {doc_id:$doc_id})
        OPTIONAL MATCH (c:Chunk {doc_id:d.doc_id})
        RETURN properties(d) AS p,
               count(DISTINCT c) AS chunks,
               count(DISTINCT CASE WHEN c.embedding IS NOT NULL THEN c.chunk_id END) AS embedded_chunks
    """, doc_id=doc_id)
    if not rows:
        raise DocumentNotFound("Dokumen tidak ditemukan.")
    return _public(rows[0]["p"], rows[0]["chunks"], rows[0]["embedded_chunks"])


def _stored_file(doc_id: str, suffix: str, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()[:16]
    return f"{doc_id}__{digest}{suffix}"


def _next_document_id(db: DB) -> str:
    """Allocate a readable sequential ID in the API-owned DOC-API namespace."""
    rows = db.write("""
        OPTIONAL MATCH (d:Document)
        WITH max(CASE
            WHEN d.doc_id =~ '^DOC-API-[0-9]+$'
            THEN toInteger(substring(d.doc_id, 8))
            ELSE 0
        END) AS existing_max
        MERGE (s:IngestState {state_id:'api_document_id_sequence'})
        ON CREATE SET s.api_document_id_last=coalesce(existing_max, 0)
        SET s.api_document_id_last =
            CASE
                WHEN coalesce(s.api_document_id_last, 0) < coalesce(existing_max, 0)
                THEN coalesce(existing_max, 0)
                ELSE s.api_document_id_last
            END + 1
        RETURN s.api_document_id_last AS value
    """)
    if not rows or rows[0].get("value") is None:
        raise DocumentStorageError("ID dokumen tidak berhasil dibuat.")
    return f"DOC-API-{int(rows[0]['value']):06d}"


def _run_ingestion(db: DB, doc: dict[str, Any], metadata_payload: dict[str, Any],
                   upload_hash: str, original_name: str, replace_metadata: bool) -> dict[str, Any]:
    fingerprint = ingest._ingest_fingerprint(doc)
    ingest._set_ingest_status(db, doc["doc_id"], fingerprint, "processing")
    result = ingest.ingest_document(db, doc, replace_metadata=replace_metadata)
    if result.get("status") != "complete":
        ingest._set_ingest_status(db, doc["doc_id"], fingerprint, "incomplete",
                                  result.get("chunks"), result.get("file_error"))
        raise DocumentInvalid(result.get("file_error") or "Ingestion dokumen belum lengkap.")
    db.write("""
        MATCH (d:Document {doc_id:$doc_id})
        SET d.ingest_source='api', d.api_metadata_json=$metadata_json,
            d.api_upload_hash=$upload_hash, d.api_original_file_name=$original_name
    """, doc_id=doc["doc_id"],
         metadata_json=json.dumps(metadata_payload, ensure_ascii=False, sort_keys=True),
         upload_hash=upload_hash, original_name=original_name)
    ingest._set_ingest_status(db, doc["doc_id"], fingerprint, "complete", result.get("chunks"))
    return result


def create_document(db: DB, title: str, original_name: str,
                    content: bytes, metadata_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata_payload = metadata_payload or {}
    if not title or len(title) > 1000:
        raise DocumentInvalid("title wajib diisi dan maksimal 1.000 karakter.")
    suffix = _check_upload(original_name, content)
    payload_hash = _upload_hash(content, title, metadata_payload)
    doc_id = _next_document_id(db)

    stored_name = _stored_file(doc_id, suffix, content)
    API_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = API_UPLOAD_DIR / stored_name
    try:
        with path.open("xb") as handle:
            handle.write(content)
        extract.extract_blocks(path)  # Validasi format sebelum mengganti data di graf.
        doc = _build_document(doc_id, title, stored_name, metadata_payload)
        _run_ingestion(db, doc, metadata_payload, payload_hash, Path(original_name).name, True)
        return {"status": "created", "document": get_document(db, doc_id)}
    except DocumentError:
        path.unlink(missing_ok=True)
        _purge_failed_create(db, doc_id)
        raise
    except Exception as exc:  # noqa: BLE001
        path.unlink(missing_ok=True)
        _purge_failed_create(db, doc_id)
        raise DocumentStorageError(f"Dokumen gagal diproses: {exc}") from exc


def _purge_failed_create(db: DB, doc_id: str) -> None:
    try:
        db.write_many([
            ("MATCH (c:Chunk {doc_id:$doc_id}) DETACH DELETE c", {"doc_id": doc_id}),
            ("MATCH (d:Document {doc_id:$doc_id}) DETACH DELETE d", {"doc_id": doc_id}),
        ])
    except Exception:
        pass


def update_document(db: DB, doc_id: str, title: str | None,
                    original_name: str | None, content: bytes | None,
                    metadata_payload: dict[str, Any] | None) -> dict[str, Any]:
    old = _query_document(db, doc_id)
    if not old:
        raise DocumentNotFound("Dokumen tidak ditemukan.")
    if content is None and metadata_payload is None and title is None:
        raise DocumentInvalid("PUT memerlukan file, title, atau metadata_json.")

    old_api_metadata = {}
    try:
        old_api_metadata = json.loads(old.get("api_metadata_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        old_api_metadata = {}
    metadata_replaced = metadata_payload is not None
    current_file = old.get("file_name") or ""
    if content is None:
        source = extract.find_file(S.docs_dir, current_file)
        if source is None:
            raise DocumentInvalid("File sumber tidak tersedia; sertakan file baru pada PUT.")
        content = source.read_bytes()
        original_name = original_name or old.get("api_original_file_name") or source.name
        suffix = source.suffix.lower()
        _check_upload(source.name, content)
        file_name = current_file
        new_path = None
    else:
        original_name = original_name or "document" + Path(current_file).suffix
        suffix = _check_upload(original_name, content)
        file_name = _stored_file(doc_id, suffix, content)
        API_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        new_path = API_UPLOAD_DIR / file_name
        if not new_path.exists():
            with new_path.open("xb") as handle:
                handle.write(content)
        elif new_path.read_bytes() != content:
            raise DocumentStorageError("Benturan nama file; coba ulangi permintaan.")
        try:
            extract.extract_blocks(new_path)
        except Exception:
            new_path.unlink(missing_ok=True)
            raise

    data = metadata_payload if metadata_replaced else old_api_metadata
    if not metadata_replaced and not old_api_metadata:
        # Dokumen yang masuk sebelum endpoint ini tetap mempertahankan metadata inti.
        data = {
            "description": old.get("description"), "benefit": old.get("benefit"),
            "year": old.get("year"), "category": old.get("category"),
            "unit_kerja": old.get("unit_kerja"), "document_url": old.get("document_url"),
            "output_type": old.get("output_type"), "knowledge_type": old.get("knowledge_type"),
            "classification": old.get("classification"), "access_rights": old.get("access_rights"),
        }
    new_title = (title or old.get("title") or "").strip()
    if not new_title or len(new_title) > 1000:
        raise DocumentInvalid("title maksimal 1.000 karakter.")
    doc = _build_document(doc_id, new_title, file_name, data, existing=old)
    payload_hash = _upload_hash(content, new_title, data)
    if old.get("api_upload_hash") == payload_hash and not metadata_replaced:
        current_api_file = API_UPLOAD_DIR / str(old.get("file_name") or "")
        if new_path is not None and new_path.exists() and new_path != current_api_file:
            new_path.unlink(missing_ok=True)
        return {"status": "unchanged", "document": get_document(db, doc_id)}

    try:
        if new_path is not None:
            extract.extract_blocks(new_path)
        _run_ingestion(db, doc, data, payload_hash,
                       Path(original_name or current_file).name, metadata_replaced)
        if old.get("ingest_source") == "api" and new_path is not None:
            prior = API_UPLOAD_DIR / current_file
            if prior != new_path:
                prior.unlink(missing_ok=True)
        return {"status": "updated", "document": get_document(db, doc_id)}
    except DocumentError:
        if new_path is not None and new_path.exists() and old.get("ingest_source") != "api":
            new_path.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        if new_path is not None and new_path.exists() and old.get("ingest_source") != "api":
            new_path.unlink(missing_ok=True)
        raise DocumentStorageError(f"Dokumen gagal diperbarui: {exc}") from exc


def delete_document(db: DB, doc_id: str) -> dict[str, Any]:
    old = _query_document(db, doc_id)
    if not old:
        raise DocumentNotFound("Dokumen tidak ditemukan.")
    qids = [row["question_id"] for row in db.read("""
        MATCH (q:Question)-[:ASKED_ABOUT]->(target)
        WHERE (target:Document AND target.doc_id=$doc_id)
           OR (target:Chunk AND target.doc_id=$doc_id)
        RETURN DISTINCT q.question_id AS question_id
    """, doc_id=doc_id) if row.get("question_id")]
    chunks = [row["chunk_id"] for row in db.read(
        "MATCH (c:Chunk {doc_id:$doc_id}) RETURN c.chunk_id AS chunk_id", doc_id=doc_id
    ) if row.get("chunk_id")]
    db.write_many([
        ("""MATCH (q:Question)-[r:ASKED_ABOUT]->(target)
            WHERE (target:Document AND target.doc_id=$doc_id)
               OR (target:Chunk AND target.doc_id=$doc_id)
            DELETE r""", {"doc_id": doc_id}),
        ("""MATCH (q:Question)-[:ANSWERED_BY]->(a:Answer)
            WHERE q.question_id IN $question_ids
            SET a.cited_chunk_ids=[x IN coalesce(a.cited_chunk_ids, []) WHERE NOT x IN $chunk_ids]""",
         {"question_ids": qids, "chunk_ids": chunks}),
        ("""MATCH (q:Question)-[:ANSWERED_BY]->(a:Answer)
            WHERE q.question_id IN $question_ids AND NOT (q)-[:ASKED_ABOUT]->()
            DETACH DELETE a""", {"question_ids": qids}),
        ("""MATCH (q:Question)
            WHERE q.question_id IN $question_ids AND NOT (q)-[:ASKED_ABOUT]->()
            DETACH DELETE q""", {"question_ids": qids}),
        ("MATCH (c:Chunk {doc_id:$doc_id}) DETACH DELETE c", {"doc_id": doc_id}),
        ("MATCH (d:Document {doc_id:$doc_id}) DETACH DELETE d", {"doc_id": doc_id}),
    ])
    file_deleted = False
    if old.get("ingest_source") == "api":
        filename = Path(str(old.get("file_name") or "")).name
        target = API_UPLOAD_DIR / filename
        if target.parent.resolve() == API_UPLOAD_DIR.resolve() and target.exists():
            target.unlink()
            file_deleted = True
    return {"status": "deleted", "doc_id": doc_id, "file_deleted": file_deleted}
