"""rag_local_ai.py — Fully offline RAG: local PDFs -> Qdrant -> local Gemma.

Model handling:
  - If GEMMA_GGUF already exists in .model_cache/, it is used as-is.
  - If it is missing, the script attempts a ONE-TIME download using HF_TOKEN
    from .env, then proceeds offline. After the first successful run, the
    script never touches the network again.

Run:
    python rag_local_ai.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

# Reuse all retrieval & ingestion helpers from the cloud version.
import rag as rag_core

load_dotenv()

# --- Config ----------------------------------------------------------------
# Model cache directory (matches docker-compose mount + HF_HOME).
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "/app/.model_cache"))

GEMMA_REPO_ID = "bartowski/gemma-2-2b-it-GGUF"
GEMMA_FILENAME = "gemma-2-2b-it-Q4_K_M.gguf"

# Full path to the local model. If the file is present, no download occurs.
GEMMA_GGUF = Path(
    os.getenv("GEMMA_GGUF", str(MODEL_CACHE_DIR / GEMMA_FILENAME))
)

HF_TOKEN = os.getenv("HF_TOKEN")

GEMMA_TEMP = float(os.getenv("GEMMA_TEMP", "0.7"))
GEMMA_TOP_K = int(os.getenv("GEMMA_TOP_K", "50"))
GEMMA_TOP_P = float(os.getenv("GEMMA_TOP_P", "0.95"))
GEMMA_MAX_TOKENS = int(os.getenv("GEMMA_MAX_TOKENS", "512"))
GEMMA_CTX = int(os.getenv("GEMMA_CTX", "4096"))

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer using ONLY the provided context. "
    'If the answer is not in the context, reply: "I don\'t have enough information '
    'in the provided documents." Cite sources as [filename, p.N].'
)


# --- One-time model acquisition -------------------------------------------
def ensure_gemma_present() -> None:
    """Download the GGUF exactly once; no-op if already on disk.

    This is the ONLY function that may touch the network. After the first
    successful run, GEMMA_GGUF exists and this returns immediately.
    """
    global GEMMA_GGUF
    if GEMMA_GGUF.exists():
        size_mb = GEMMA_GGUF.stat().st_size / (1024 * 1024)
        print(f"[gemma] Found local model: {GEMMA_GGUF} ({size_mb:.0f} MB)")
        return

    print(f"[gemma] Model missing at {GEMMA_GGUF} — one-time download required.")
    if not HF_TOKEN:
        print("❌ HF_TOKEN not set in .env; cannot download gated model.")
        print("   Add HF_TOKEN=hf_... to .env, or place the GGUF manually at:")
        print(f"   {GEMMA_GGUF}")
        sys.exit(1)

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[gemma] Downloading {GEMMA_REPO_ID}/{GEMMA_FILENAME} ...")
    try:
        path = hf_hub_download(
            repo_id=GEMMA_REPO_ID,
            filename=GEMMA_FILENAME,
            token=HF_TOKEN,
            local_dir=str(MODEL_CACHE_DIR),
        )
    except Exception as exc:
        print(f"❌ Download failed: {exc}")
        print("   If this is a gated model, accept the license on the HF page.")
        sys.exit(1)

    print(f"✅ Downloaded to: {path}")
    # Defensive: confirm the expected path now exists (in case of rename).
    if not GEMMA_GGUF.exists():
        # hf_hub_download may return a different path if local_dir layout changed.
        # Fall back to the returned path.
        print(f"[gemma] Note: expected {GEMMA_GGUF}, got {path}. Using returned path.")
        GEMMA_GGUF = Path(path)


# --- Model load ------------------------------------------------------------
def load_gemma() -> Llama:
    """Load the GGUF model strictly from local disk (after ensure_gemma_present)."""
    ensure_gemma_present()  # no-op if present; downloads once if missing
    if not GEMMA_GGUF.exists():
        print(f"❌ Air-gap model not found after download attempt: {GEMMA_GGUF}")
        sys.exit(1)

    print(f"[gemma] Loading local GGUF: {GEMMA_GGUF} (n_ctx={GEMMA_CTX})")
    llm = Llama(
        model_path=str(GEMMA_GGUF),
        n_ctx=GEMMA_CTX,
        n_threads=max(1, (os.cpu_count() or 4) - 1),
        verbose=False,
    )
    print("[gemma] Ready (fully offline).")
    return llm


# --- Query ----------------------------------------------------------------
def answer_offline(question: str, qdrant_client, embedder, llm: Llama) -> None:
    qvec = embedder.encode(
        f"query: {question}", normalize_embeddings=True
    ).tolist()

    response = qdrant_client.query_points(
        collection_name=rag_core.COLLECTION,
        query=qvec,
        limit=rag_core.TOP_K,
        with_payload=True,
    )
    hits = response.points
    if not hits:
        print("⚠️  No chunks retrieved. Is any PDF in DATA_DIR?")
        return

    context, sources = rag_core.build_context(hits)

    # Gemma 2 has no system role — fold instructions into the user turn.
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (with [filename, p.N] citations):"
    )

    output = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=GEMMA_TEMP,
        top_k=GEMMA_TOP_K,
        top_p=GEMMA_TOP_P,
        max_tokens=GEMMA_MAX_TOKENS,
    )

    text = output["choices"][0]["message"]["content"].strip()
    print("\n💡 Answer (local Gemma):\n" + text)
    print("\n📚 Sources:")
    for s in sources:
        print(f"  - {s['source']} (p.{s['page']})  score={s['score']:.3f}")

def run_repl_offline(qdrant_client, embedder, llm: Llama) -> None:
    print("✅ Ready (offline). Type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            q = input("❓ ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in rag_core.QUIT_WORDS:
            break
        if not q:
            continue
        answer_offline(q, qdrant_client, embedder, llm)
    print("👋 Bye.")


# --- Main ------------------------------------------------------------------
def main() -> int:
    pdfs = rag_core.find_pdfs()
    if not pdfs:
        rag_core.print_no_pdfs()
        return 1

    print("🔌 Air-gapped mode: connecting to local Qdrant & loading models...")
    client = rag_core.get_qdrant()
    embedder = rag_core.load_embedder()
    llm = load_gemma()  # downloads once if missing, then offline

    rc = rag_core.run_ingest(client, embedder, pdfs)
    if rc != 0:
        return rc

    run_repl_offline(client, embedder, llm)
    return 0


if __name__ == "__main__":
    sys.exit(main())