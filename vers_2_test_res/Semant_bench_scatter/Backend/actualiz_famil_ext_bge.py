# -*- coding: utf-8 -*-
"""
actualiz_famil_ext_bge.py - VERSIÓN CORREGIDA (STRINGS PARA FAMILIAS)
Compara embeddings externos vs internos (BGE-M3) y asigna familias _LLAM.
Umbral de distancia coseno: 0.45 (≈55% similitud o más)
"""
import cx_Oracle
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import chromadb
import logging
import time
import difflib
import numpy as np

# ================= CONFIGURACIÓN =================
PROJECT_ROOT = r"X:\proyecto_ai_ANDARES"
DB_USER = "DB_USER"
DB_PASS = "DB_PASS"
DB_DSN  = "DB_IP:DB_PORT/SERVICE_NAME"

CHROMA_EXT_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "chroma_db_bge", "externos")
CHROMA_INT_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "chroma_db_bge", "internos")
COL_EXT_NAME    = "inventarios_externos_bge"
COL_INT_NAME    = "inv_internos_bge"

POLOS = [
    "ALM_MV_EST_ART_HOLGUIN", "ALM_MV_EST_ART_CENTRO",
    "ALM_MV_EST_ART_OCCIDENTE", "ALM_MV_EST_ART_OCCIDENTE2",
    "ALM_MV_EST_ART_CAMAGUEY", "ALM_MV_EST_ART_CAY_COCO",
    "ALM_MV_EST_ART_VARADERO"
]

COSINE_DISTANCE_THRESHOLD = 0.45
READ_CHUNK_SIZE = 10000
COMMIT_BATCH_SIZE = 50
# =================================================

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S")

def to_native(value):
    """Convierte valores de Numpy a tipos nativos de Python de forma segura."""
    if value is None: return None
    if isinstance(value, np.ndarray): return value.item() if value.size == 1 else None
    if hasattr(value, 'item'): return value.item()
    return value

def parse_cod_art(cod_art_str: str):
    """
    Extrae las 4 familias como STRINGS para preservar ceros a la izquierda.
    Ej: '459702999900' -> ('459', '7', '02', '9999')
    """
    cod = str(cod_art_str).strip()
    if len(cod) < 10: 
        return None
    try:
        # ✅ DEVOLVER STRINGS (no int) para preservar formato exacto
        fam1 = cod[0:3]    # 3 caracteres: '459'  → CODIGO_GRUPO
        fam2 = cod[3]      # 1 carácter: '7'      → CODIGO_FAMILIA
        fam3 = cod[4:6]    # 2 caracteres: '02'   → CODIGO_SUBFAM
        fam4 = cod[6:10]   # 4 caracteres: '9901' → CODIGO_ESPECIFICO
        return fam1, fam2, fam3, fam4
    except Exception: 
        return None

def buscar_cod_art_en_polos(cursor, descripcion_interna: str):
    desc_norm = descripcion_interna.strip().upper()
    prefix = desc_norm[:35]
    for polo in POLOS:
        try:
            cursor.execute(f"SELECT COD_ART FROM {polo} WHERE TRIM(UPPER(DESCRIPCION)) = :1", (desc_norm,))
            row = cursor.fetchone()
            if row and row[0]: return row[0]

            if len(prefix) >= 15:
                cursor.execute(f"SELECT COD_ART FROM {polo} WHERE UPPER(DESCRIPCION) LIKE :1 AND ROWNUM = 1", (f"{prefix}%",))
                row = cursor.fetchone()
                if row and row[0]: return row[0]

            cursor.execute(f"SELECT DESCRIPCION, COD_ART FROM {polo}")
            todas = cursor.fetchall()
            if todas:
                mejores = []
                for desc_db, cod_art in todas:
                    if desc_db:
                        ratio = difflib.SequenceMatcher(None, desc_norm, str(desc_db).strip().upper()).ratio()
                        if ratio >= 0.85:
                            mejores.append((ratio, cod_art))
                if mejores:
                    mejores.sort(reverse=True, key=lambda x: x[0])
                    return mejores[0][1]
        except cx_Oracle.Error:
            continue
    return None

def main():
    logging.info("🚀 INICIANDO ACTUALIZACIÓN DE FAMILIAS EXTERNAS [BGE-M3]")
    
    try:
        conn = cx_Oracle.connect(user=DB_USER, password=DB_PASS, dsn=DB_DSN)
        logging.info("🔗 Conexión a Oracle 11g establecida.")
    except Exception as e:
        logging.error(f"❌ Fallo conectando a Oracle: {e}")
        return

    try:
        os.makedirs(CHROMA_EXT_PATH, exist_ok=True)
        os.makedirs(CHROMA_INT_PATH, exist_ok=True)
        client_ext = chromadb.PersistentClient(path=CHROMA_EXT_PATH) 
        client_int = chromadb.PersistentClient(path=CHROMA_INT_PATH)
        col_ext = client_ext.get_collection(COL_EXT_NAME)
        col_int = client_int.get_collection(COL_INT_NAME)
        logging.info("📦 Colecciones ChromaDB (BGE) cargadas.")
    except Exception as e:
        logging.error(f"❌ Error inicializando ChromaDB: {e}")
        conn.close()
        return

    query = """
        SELECT ID_DESC_INV_EXT FROM IA_DESCRIPCIONES_INV_EXTERNOS
        WHERE VECTORIZADO_LLAM = 1
          AND (FAMILIA_NIVEL1_LLAM IS NULL OR FAMILIA_NIVEL2_LLAM IS NULL OR 
               FAMILIA_NIVEL3_LLAM IS NULL OR FAMILIA_NIVEL4_LLAM IS NULL)
    """

    cursor_fetch = conn.cursor()
    cursor_fetch.execute(query)
    cursor_work = conn.cursor()

    batch_updates = []
    total_processed = 0
    start_time = time.time()

    while True:
        records = cursor_fetch.fetchmany(READ_CHUNK_SIZE)
        if len(records) == 0:
            break
            
        logging.info(f"📥 Procesando bloque de {len(records)} registros... (Total: {total_processed})")

        for row in records:
            id_ext = int(row[0])
            total_processed += 1
            try:
                # 1. Obtener embedding externo
                ext_data = col_ext.get(ids=[str(id_ext)], include=["embeddings"])
                emb_list = ext_data.get("embeddings")
                
                if emb_list is None: continue
                size_emb = emb_list.size if isinstance(emb_list, np.ndarray) else len(emb_list)
                if size_emb == 0: continue
                emb_ext = emb_list[0]

                # 2. Búsqueda semántica en internos
                query_res = col_int.query(query_embeddings=[emb_ext], n_results=20, include=["metadatas", "distances"])
                distances_raw = query_res.get("distances")
                metadatas_raw = query_res.get("metadatas")
                
                if distances_raw is None or metadatas_raw is None: continue
                
                distances = distances_raw[0]
                metadatas = metadatas_raw[0]

                if distances is None or (isinstance(distances, np.ndarray) and distances.size == 0) or len(distances) == 0:
                    continue

                candidatos = []
                for d, m in zip(distances, metadatas):
                    d_native = to_native(d)
                    if isinstance(d_native, (int, float)) and d_native <= COSINE_DISTANCE_THRESHOLD:
                        candidatos.append((d_native, m))
                
                if len(candidatos) == 0: continue

                mejor_meta = candidatos[0][1]
                id_int = to_native(mejor_meta.get("id_desc_inv_int"))
                if id_int is None or (isinstance(id_int, float) and np.isnan(id_int)): continue

                # 3. Obtener descripción interna
                cursor_work.execute("SELECT DESCRIPCION FROM IA_DESCRIPCIONES_INV_INTERNO WHERE ID_DESC_INV_INT = :1", (int(id_int),))
                desc_int_row = cursor_work.fetchone()
                if desc_int_row is None or desc_int_row[0] is None: continue
                desc_interna = str(desc_int_row[0]).strip()

                # 4. Buscar COD_ART en tablas POLOS
                cod_art = buscar_cod_art_en_polos(cursor_work, desc_interna)
                if cod_art is None: continue

                # 5. Parsear familias (AHORA DEVUELVE STRINGS)
                familias = parse_cod_art(cod_art)
                if familias is None: continue

                # ✅ batch_updates ahora contiene strings: ('459', '7', '0299', '99', id_ext)
                batch_updates.append((familias[0], familias[1], familias[2], familias[3], id_ext))

                # 💾 Commit por lotes
                if len(batch_updates) >= COMMIT_BATCH_SIZE:
                    cursor_work.executemany(
                        "UPDATE IA_DESCRIPCIONES_INV_EXTERNOS SET FAMILIA_NIVEL1_LLAM=:1, FAMILIA_NIVEL2_LLAM=:2, FAMILIA_NIVEL3_LLAM=:3, FAMILIA_NIVEL4_LLAM=:4 WHERE ID_DESC_INV_EXT=:5",
                        batch_updates
                    )
                    conn.commit()
                    elapsed = time.time() - start_time
                    logging.info(f"✅ {len(batch_updates)} actualizados en DB | Tiempo: {elapsed:.1f}s")
                    batch_updates.clear()

            except Exception as e:
                logging.error(f"❌ Error en ID {id_ext}: {e}")

    # Commit final
    if len(batch_updates) > 0:
        cursor_work.executemany(
            "UPDATE IA_DESCRIPCIONES_INV_EXTERNOS SET FAMILIA_NIVEL1_LLAM=:1, FAMILIA_NIVEL2_LLAM=:2, FAMILIA_NIVEL3_LLAM=:3, FAMILIA_NIVEL4_LLAM=:4 WHERE ID_DESC_INV_EXT=:5",
            batch_updates
        )
        conn.commit()
        logging.info(f"✅ Lote final de {len(batch_updates)} registros actualizado.")

    cursor_fetch.close()
    cursor_work.close()
    conn.close()
    total_time = time.time() - start_time
    logging.info(f"🏁 FINALIZADO. Tiempo total: {total_time:.1f}s | Registros procesados: {total_processed}")

if __name__ == "__main__":
    main()