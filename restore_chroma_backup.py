import json
import os
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

load_dotenv()

BACKUP_JSON_PATH = "backup_chroma_pindad.json"
TARGET_CHROMA_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-m3")

# Pemetaan nama koleksi backup -> ID divisi resmi di divisions_db.json
COLLECTION_MAPPING = {
    "PEMASARAN__PENJUALAN__DAN_MAINTENANCE_REPAIR_OVERHAUL": "MRO",
    "PRODUK_PERTAHANAN_PINDAD": "MRO",
    "TANGGUNG_JAWAB_SOSIAL": "TJSL",
    "PENJAMINAN_MUTU_QUALITY_ASSURANCE_K3LH": "K3LH",
    "RANTAI_PASOK_SUPPLY_CHAIN": "SCM",
}

HCM_PDF_CANDIDATES = [
    os.path.join("data", "FAQ_HCM_All (1).pdf"),
    os.path.join("data", "FAQ_HCM_All.pdf"),
]


def main():
    if not os.path.exists(BACKUP_JSON_PATH):
        raise FileNotFoundError(f"File backup tidak ditemukan: {BACKUP_JSON_PATH}")

    print(f"Memuat model embedding: {EMBED_MODEL_NAME} ...")
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)

    with open(BACKUP_JSON_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)

    collections_data = payload.get("collections", {})
    client = chromadb.PersistentClient(path=TARGET_CHROMA_PATH)

    # Kelompokkan berdasarkan target division ID dan hitung ulang embedding
    grouped = {}
    for src_name, target_div in COLLECTION_MAPPING.items():
        if src_name not in collections_data:
            continue
        col_data = collections_data[src_name]
        entry = grouped.setdefault(target_div, {"ids": [], "documents": [], "metadatas": []})
        for idx, doc_id in enumerate(col_data.get("ids", [])):
            meta = dict((col_data.get("metadatas") or [{}])[idx] or {})
            meta["division"] = target_div
            entry["ids"].append(doc_id)
            entry["documents"].append(col_data["documents"][idx])
            entry["metadatas"].append(meta)

    for target_div, items in grouped.items():
        try:
            client.delete_collection(target_div)
        except Exception:
            pass
        col = client.create_collection(target_div)
        if items["ids"]:
            embeddings = embed_model.get_text_embedding_batch(items["documents"])
            col.add(
                ids=items["ids"],
                documents=items["documents"],
                metadatas=items["metadatas"],
                embeddings=embeddings,
            )
        print(f"[OK] Re-embedded {target_div}: {col.count()} records (dim={len(embeddings[0]) if items['ids'] else 0})")

    # Re-index HCM dari file PDF lokal agar dimensi sama (1024)
    hcm_pdf = next((p for p in HCM_PDF_CANDIDATES if os.path.exists(p)), None)
    if hcm_pdf:
        try:
            client.delete_collection("HCM")
        except Exception:
            pass
        col = client.create_collection("HCM")
        reader = PdfReader(hcm_pdf)
        text_content = "\n".join((p.extract_text() or "") for p in reader.pages)
        doc = Document(text=text_content, metadata={"filename": os.path.basename(hcm_pdf), "division": "HCM"})
        vector_store = ChromaVectorStore(chroma_collection=col)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context,
            embed_model=embed_model,
        )
        index.insert(doc)
        sample_emb = col.get(limit=1, include=["embeddings"])["embeddings"]
        dim = len(sample_emb[0]) if sample_emb is not None and len(sample_emb) > 0 else 0
        print(f"[OK] Re-indexed HCM dari {hcm_pdf}: {col.count()} records (dim={dim})")
    else:
        print("[WARN] File PDF HCM tidak ditemukan di folder data/, koleksi HCM belum di-reindex.")

    print("\nStatus seluruh koleksi di", os.path.abspath(TARGET_CHROMA_PATH))
    for col in client.list_collections():
        print(f" - {col.name}: {col.count()} records")


if __name__ == "__main__":
    main()
