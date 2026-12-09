"""rag.py — Ingest PDFs from DATA_DIR into Qdrant, then run a Q&A REPL.

Run with no arguments:
    python rag.py

Exit the REPL with 'quit', 'exit', ':q', Ctrl-D, or Ctrl-C.
"""
import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

load_dotenv()

# --- Config ----------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_GRPC_PORT = int(os.getenv("QDRANT_GRPC_PORT", "6334"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_chunks")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
HF_TOKEN = os.getenv("HF_TOKEN")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TOP_K = int(os.getenv("TOP_K", "5"))
RETRIEVAL_OVERFETCH = 5
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 32

HASHES_PATH = DATA_DIR / "file_hashes.json"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer using ONLY the provided context. "
    'If the answer is not in the context, reply: "I don\'t have enough information '
    'in the provided documents." Cite sources as [filename, p.N].'
)

QUIT_WORDS = {"quit", "exit", "q"}


# --- Clients ---------------------------------------------------------------
def get_qdrant() -> QdrantClient:
    try:
        client = QdrantClient(
            host=QDRANT_HOST, grpc_port=QDRANT_GRPC_PORT, prefer_grpc=True, timeout=30.0
        )
        client.get_collections()
        print(f"[qdrant] Connected via gRPC to {QDRANT_HOST}:{QDRANT_GRPC_PORT}")
        return client
    except Exception as exc:
        print(f"[qdrant] gRPC failed ({exc}); falling back to HTTP")
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=30.0)
        client.get_collections()
        print(f"[qdrant] Connected via HTTP to {QDRANT_HOST}:{QDRANT_PORT}")
        return client


def load_embedder() -> SentenceTransformer:
    print(f"[hf] Loading embedding model: {EMBEDDING_MODEL}")
    return SentenceTransformer(
        EMBEDDING_MODEL,
        token=HF_TOKEN or None,
        model_kwargs={"use_safetensors": True},
    )


def get_gemini() -> genai.Client:
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not set")
    return genai.Client(api_key=GOOGLE_API_KEY)


# --- Hashing ---------------------------------------------------------------
def file_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def load_hashes() -> dict[str, str]:
    if not HASHES_PATH.exists():
        return {}
    try:
        return json.loads(HASHES_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"⚠️  Could not read {HASHES_PATH.name} ({exc}); treating as empty.")
        return {}


def save_hashes(hashes: dict[str, str]) -> None:
    HASHES_PATH.write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


# --- Ingest ----------------------------------------------------------------
def chunk_text(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def extract_pdf(path: Path) -> list[dict]:
    reader = PdfReader(str(path))
    records: list[dict] = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        for i, chunk in enumerate(chunk_text(text)):
            doc_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{path.name}:{page_num}:{i}:{hashlib.md5(chunk.encode()).hexdigest()}",
                )
            )
            records.append(
                {
                    "id": doc_id,
                    "text": chunk,
                    "metadata": {
                        "source": path.name,
                        "page": page_num + 1,
                        "chunk_index": i,
                    },
                }
            )
    return records


def ensure_collection(client: QdrantClient, vector_size: int) -> None:
    if client.collection_exists(COLLECTION):
        return
    print(f"[qdrant] Creating collection '{COLLECTION}' (dim={vector_size})")
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=qmodels.VectorParams(
            size=vector_size, distance=qmodels.Distance.COSINE
        ),
    )


def delete_chunks_for_source(client: QdrantClient, source: str) -> None:
    client.delete(
        collection_name=COLLECTION,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="source", match=qmodels.MatchValue(value=source)
                    )
                ]
            )
        ),
        wait=True,
    )


def find_pdfs() -> list[Path]:
    return sorted(DATA_DIR.glob("**/*.pdf"))


def print_no_pdfs() -> None:
    print(f"❌ No PDFs found in {DATA_DIR}. Add some and retry.")


def run_ingest(
    client: QdrantClient,
    model: SentenceTransformer,
    pdfs: list[Path] | None = None,
) -> int:
    if pdfs is None:
        pdfs = find_pdfs()
    if not pdfs:
        print_no_pdfs()
        return 1
    print(f"📄 Found {len(pdfs)} PDF(s) in {DATA_DIR}")

    ensure_collection(client, model.get_embedding_dimension())

    hashes = load_hashes()
    on_disk = {p.name for p in pdfs}
    embedded = 0
    skipped = 0
    changed = False

    # Remove chunks for PDFs deleted from disk
    for name in [n for n in hashes if n not in on_disk]:
        print(f"🗑️  {name} no longer on disk — removing its chunks")
        delete_chunks_for_source(client, name)
        del hashes[name]
        changed = True

    for pdf in pdfs:
        current = file_md5(pdf)
        if hashes.get(pdf.name) == current:
            print(f"⏭️  {pdf.name} unchanged (md5={current[:8]}…) — skipping")
            skipped += 1
            continue

        print(f"\n📥 Processing {pdf.name}  (md5={current[:8]}…)")

        if pdf.name in hashes:
            print(f"   🗑️  Removing stale chunks for {pdf.name}")
            delete_chunks_for_source(client, pdf.name)

        try:
            records = extract_pdf(pdf)
        except Exception as exc:
            print(f"   ⚠️  Failed to read {pdf.name}: {exc} — skipping")
            continue
        if not records:
            print(f"   ⚠️  No text extracted — skipping")
            continue

        print(f"   ✂️  {len(records)} chunks")

        t0 = time.time()
        for i in range(0, len(records), BATCH_SIZE):
            batch = records[i : i + BATCH_SIZE]
            vectors = model.encode(
                [f"passage: {r['text']}" for r in batch],
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            points = [
                qmodels.PointStruct(
                    id=r["id"],
                    vector=v,
                    payload={"text": r["text"], **r["metadata"]},
                )
                for r, v in zip(batch, vectors)
            ]
            client.upsert(collection_name=COLLECTION, points=points, wait=True)

        hashes[pdf.name] = current
        changed = True
        embedded += len(records)
        print(f"   ✅ Uploaded in {time.time() - t0:.1f}s")

    if changed:
        save_hashes(hashes)

    print(
        f"\n🎉 Done. {embedded} chunks embedded, "
        f"{skipped} PDF(s) skipped as unchanged."
    )
    return 0


# --- Query -----------------------------------------------------------------
def retrieve_deduped(
    client: QdrantClient, qvec: list[float], top_k: int = TOP_K
) -> list[qmodels.ScoredPoint]:
    """Retrieve candidates, keep the best-scoring chunk per (source, page), truncate to top_k."""
    response = client.query_points(
        collection_name=COLLECTION,
        query=qvec,
        limit=top_k * RETRIEVAL_OVERFETCH,
        with_payload=True,
    )
    best_per_page: dict[tuple[str, int], qmodels.ScoredPoint] = {}
    for h in response.points:
        p = h.payload or {}
        key = (p.get("source", "?"), p.get("page", "?"))
        if key not in best_per_page or h.score > best_per_page[key].score:
            best_per_page[key] = h
    return sorted(best_per_page.values(), key=lambda x: x.score, reverse=True)[:top_k]

def build_context(hits) -> tuple[str, list[dict]]:
    blocks, sources = [], []
    for h in hits:
        p = h.payload or {}
        src, page = p.get("source", "?"), p.get("page", "?")
        blocks.append(f"[{src}, p.{page}]\n{p.get('text', '')}")
        sources.append({"source": src, "page": page, "score": h.score})
    return "\n\n---\n\n".join(blocks), sources


def answer(
    question: str,
    client: QdrantClient,
    model: SentenceTransformer,
    gemini: genai.Client,
) -> None:
    qvec = model.encode(f"query: {question}", normalize_embeddings=True).tolist()
    hits = retrieve_deduped(client, qvec)
    if not hits:
        print("⚠️  No chunks retrieved. Is any PDF in DATA_DIR?")
        return

    context, sources = build_context(hits)
    prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (with [filename, p.N] citations):"
    )
    resp = gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={"system_instruction": SYSTEM_PROMPT, "temperature": 0.2},
    )

    text = getattr(resp, "text", None) or "<empty response>"
    print("\n💡 Answer:\n" + text)
    print("\n📚 Sources:")
    for s in sources:
        print(f"  - {s['source']} (p.{s['page']})  score={s['score']:.3f}")


def run_repl(
    client: QdrantClient, model: SentenceTransformer, gemini: genai.Client
) -> None:
    print("✅ Ready. Type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            q = input("❓ ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in QUIT_WORDS:
            break
        if not q:
            continue
        answer(q, client, model, gemini)
    print("👋 Bye.")


# --- Main ------------------------------------------------------------------
def main() -> int:
    pdfs = find_pdfs()
    if not pdfs:
        print_no_pdfs()
        return 1

    print("🔌 Connecting to Qdrant & loading model...")
    client = get_qdrant()
    model = load_embedder()
    gemini = get_gemini()

    rc = run_ingest(client, model, pdfs)
    if rc != 0:
        return rc

    run_repl(client, model, gemini)
    return 0


if __name__ == "__main__":
    sys.exit(main())