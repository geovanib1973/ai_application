# -*- coding: utf-8 -*-
"""
embeddings_externas_bge.py
Vectorize external descriptions with BGE-M3 and save them to ChromaDB. 
Update VECTORIZED_CALL in Oracle.
"""
import os
import cx_Oracle
import chromadb
from llama_cpp import Llama
import logging
import time
import numpy as np

# ================= CONFIGURACIÓN =================
PROJECT_ROOT = r"X:\proyecto_ai_ANDARES"
DB_USER = "USER_NAME"
DB_PASS = "User_Passw"
DB_DSN  = "host_IP:port numbert/SERVICE_NAME"

MODEL_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "comparar_desc", "bge-m3-Q4_K_M.gguf")
CHROMA_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "chroma_db_bge", "externos")
COLLECTION_NAME = "inventarios_externos_bge"

BATCH_SIZE = 50
# =================================================

os.environ["ANONYMIZED_TELEMETRY"] = "False"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S"
)

def main():
    if not os.path.exists(MODEL_PATH):
        logging.error(f"❌ Model not founded in: {MODEL_PATH}")
        return

    # 1. Charge model BGE-M3
    logging.info("🔄 Charging model BGE-M3...")
    model = Llama(
        model_path=MODEL_PATH,
        embedding=True,
        n_ctx=512,
        n_threads=8,
        verbose=False
    )
    logging.info("✅ Model charged.")

    # 2. Start ChromaDB
    os.makedirs(CHROMA_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    logging.info(f"📦 ChromaDB ready in: {CHROMA_PATH}")

    # 3. Connect to Data Base
    try:
        conn = cx_Oracle.connect(user=DB_USER, password=DB_PASS, dsn=DB_DSN)
        cursor = conn.cursor()
        logging.info("🔗 Successfully Oracle Connection.")
    except Exception as e:
        logging.error(f"❌ Error connecting to Oracle: {e}")
        return

    # 4. Reed pending registers (VECTORIZADO_LLAM = 0)
    query = """
        SELECT ID_DESC_INV_EXT, DESCRIPCION 
        FROM IA_DESCRIPCIONES_INV_EXTERNOS 
        WHERE VECTORIZADO_LLAM = 0
    """
    cursor.execute(query)
    records = cursor.fetchall()
    total = len(records)
    
    if total == 0:
        logging.info("✅ There is not external pending registers from vector creation (LLAM).")
        cursor.close()
        conn.close()
        return

    logging.info(f"📊 There were founded {total} external descriptions for vector creation (BGE-M3).")


    success_ids = []
    start_time = time.time()

    for i, rec in enumerate(records, 1):
        id_ext, desc = rec
        desc_str = str(desc).strip()

        if not desc_str:
            logging.warning(f"⏭️ ID {id_ext}: Enty description, jumping.")
            continue

        try:
            # Embedding creation
            emb = model.embed(desc_str)
            
            # Save management of the structural of the embedding
            if isinstance(emb, list) and len(emb) > 0 and isinstance(emb[0], list):
                emb = emb[0]
            elif isinstance(emb, np.ndarray):
                emb = emb.tolist()

            # Minimal metadata preparation
            metadata = {"id_desc_inv_ext": int(id_ext)}

            # Save in ChromaDB
            collection.upsert(
                ids=[str(id_ext)],
                embeddings=[emb],
                documents=[desc_str],
                metadatas=[metadata]
            )
            success_ids.append(int(id_ext))

            # Update data by lots
            if len(success_ids) >= BATCH_SIZE or i == total:
                if success_ids:
                    cursor.executemany(
                        "UPDATE IA_DESCRIPCIONES_INV_EXTERNOS SET VECTORIZADO_LLAM = 1 WHERE ID_DESC_INV_EXT = :1",
                        [(sid,) for sid in success_ids]
                    )
                    conn.commit()
                    elapsed = time.time() - start_time
                    logging.info(f"✅ {len(success_ids)}/{total} vectorized | Time: {elapsed:.1f}s")
                    success_ids.clear()

        except Exception as e:
            logging.error(f"❌ Error in ID processing {id_ext}: {e}")

    cursor.close()
    conn.close()
    logging.info("🏁 External process BGE-M3 ended correctly.")

if __name__ == "__main__":
    main()