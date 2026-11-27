# -*- coding: utf-8 -*-
"""
embeddings_internas_bge.py
Vectoriza descripciones internas con BGE-M3 y guarda en ChromaDB.
Actualiza VECTORIZADO_LLAM en Oracle.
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
DB_USER = "DB_USER"
DB_PASS = "DB_PASS"
DB_DSN  = "DB_IP:DB_PORT/SERVICE_NAME"

MODEL_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "comparar_desc", "bge-m3-Q4_K_M.gguf")
CHROMA_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "chroma_db_bge", "internos")
COLLECTION_NAME = "inv_internos_bge"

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
        logging.error(f"❌ Modelo no encontrado en: {MODEL_PATH}")
        return

    logging.info("🔄 Cargando modelo BGE-M3 (modo embedding)...")
    model = Llama(
        model_path=MODEL_PATH,
        embedding=True,
        n_ctx=512,
        n_threads=8,
        verbose=False
    )
    logging.info("✅ Modelo listo.")

    os.makedirs(CHROMA_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    logging.info(f"📦 ChromaDB configurado en: {CHROMA_PATH}")

    try:
        conn = cx_Oracle.connect(user=DB_USER, password=DB_PASS, dsn=DB_DSN)
        cursor = conn.cursor()
        logging.info("🔗 Conexión a Oracle establecida.")
    except Exception as e:
        logging.error(f"❌ Error conectando a Oracle: {e}")
        return

    # Leer pendientes internos (VECTORIZADO_LLAM = 0)
    query = "SELECT ID_DESC_INV_INT, DESCRIPCION FROM IA_DESCRIPCIONES_INV_INTERNO WHERE VECTORIZADO_LLAM = 0"
    cursor.execute(query)
    records = cursor.fetchall()
    total = len(records)
    
    if total == 0:
        logging.info("✅ No hay registros internos pendientes de vectorización (LLAM).")
        cursor.close(); conn.close()
        return

    logging.info(f"📊 {total} descripciones internas por procesar (BGE-M3).")
    success_ids = []
    start_time = time.time()

    for i, (id_int, desc) in enumerate(records, 1):
        desc_str = str(desc).strip()
        if not desc_str:
            logging.warning(f"⏭️ ID {id_int}: Descripción vacía, saltando.")
            continue

        try:
            emb = model.embed(desc_str)
            if isinstance(emb, list) and isinstance(emb[0], list):
                emb = emb[0]
            elif isinstance(emb, np.ndarray):
                emb = emb.tolist()

            # Metadata mínima para internos
            metadata = {"id_desc_inv_int": int(id_int)}

            collection.upsert(
                ids=[str(id_int)],
                embeddings=[emb],
                documents=[desc_str],
                metadatas=[metadata]
            )
            success_ids.append(int(id_int))

            # Commit por lotes
            if len(success_ids) >= BATCH_SIZE or i == total:
                if success_ids:
                    cursor.executemany(
                        "UPDATE IA_DESCRIPCIONES_INV_INTERNO SET VECTORIZADO_LLAM = 1 WHERE ID_DESC_INV_INT = :1",
                        [(sid,) for sid in success_ids]
                    )
                    conn.commit()
                    elapsed = time.time() - start_time
                    logging.info(f"✅ {len(success_ids)}/{total} marcados como vectorizados | Tiempo: {elapsed:.1f}s")
                    success_ids.clear()

        except Exception as e:
            logging.error(f"❌ Error en ID {id_int}: {e}")

    cursor.close()
    conn.close()
    logging.info("🏁 Proceso interno BGE-M3 finalizado.")

if __name__ == "__main__":
    main()