import json
import os
from datetime import datetime
from dotenv import load_dotenv
import chromadb

load_dotenv()

CLEAN_COLLECTIONS = [
    "PEMASARAN__PENJUALAN__DAN_MAINTENANCE_REPAIR_OVERHAUL",
    "TANGGUNG_JAWAB_SOSIAL",
    "PENJAMINAN_MUTU_QUALITY_ASSURANCE_K3LH",
    "RANTAI_PASOK_SUPPLY_CHAIN",
    "PRODUK_PERTAHANAN_PINDAD",
]

JSON_OUTPUT_PATH = "backup_chroma_pindad.json"
LOCAL_CHROMA_PATH = "./chroma_backup_pindad"


def to_python_embeddings(embeddings):
    if embeddings is None:
        return None
    return [e.tolist() if hasattr(e, "tolist") else list(e) for e in embeddings]


def main():
    api_key = os.getenv("CHROMA_API_KEY")
    tenant = os.getenv("CHROMA_TENANT")
    database = os.getenv("CHROMA_DATABASE")

    if not api_key or not tenant or not database:
        raise ValueError("CHROMA_API_KEY, CHROMA_TENANT, dan CHROMA_DATABASE harus ada di .env")

    cloud_client = chromadb.CloudClient(
        api_key=api_key,
        tenant=tenant,
        database=database,
    )
    local_client = chromadb.PersistentClient(path=LOCAL_CHROMA_PATH)

    backup_payload = {
        "exported_at": datetime.now().isoformat(),
        "source_database": database,
        "collections": {},
    }

    total_records = 0

    for name in CLEAN_COLLECTIONS:
        cloud_col = cloud_client.get_collection(name)
        data = cloud_col.get(include=["documents", "metadatas", "embeddings"])

        ids = data.get("ids") or []
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        embeddings = to_python_embeddings(data.get("embeddings"))

        backup_payload["collections"][name] = {
            "count": len(ids),
            "collection_metadata": cloud_col.metadata,
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "embeddings": embeddings,
        }

        try:
            local_client.delete_collection(name)
        except Exception:
            pass

        create_kwargs = {"name": name}
        if cloud_col.metadata:
            create_kwargs["metadata"] = cloud_col.metadata
        local_col = local_client.create_collection(**create_kwargs)

        if ids:
            add_kwargs = {
                "ids": ids,
                "documents": documents,
                "metadatas": metadatas,
            }
            if embeddings is not None and len(embeddings) == len(ids):
                add_kwargs["embeddings"] = embeddings
            local_col.add(**add_kwargs)

        local_count = local_col.count()
        total_records += local_count
        print(f"[OK] {name}: cloud={len(ids)} -> local={local_count}")

    with open(JSON_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(backup_payload, f, ensure_ascii=False, indent=2)

    print(f"\nBackup selesai! Total {len(CLEAN_COLLECTIONS)} koleksi, {total_records} record.")
    print(f"- JSON: {os.path.abspath(JSON_OUTPUT_PATH)}")
    print(f"- ChromaDB lokal: {os.path.abspath(LOCAL_CHROMA_PATH)}")


if __name__ == "__main__":
    main()
