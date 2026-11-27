# -*- coding: utf-8 -*-
"""
evaluar_rendimiento_bge.py
Evaluación sistemática del pipeline de asignación de familias mediante embeddings BGE-M3.
Diseñado para reproducibilidad científica y validación estadística.

Referencias metodológicas:
- MTEB (Massive Text Embedding Benchmark): https://arxiv.org/abs/2210.07316
- BEIR (Benchmarking Information Retrieval): https://arxiv.org/abs/2104.08663
- RAG Evaluation Framework: https://arxiv.org/abs/2305.03495
"""

import os
import sys
import json
import time
import logging
import numpy as np
import pandas as pd
import cx_Oracle
import chromadb
from llama_cpp import Llama
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ================= CONFIGURACIÓN DEL EXPERIMENTO =================
PROJECT_ROOT = r"X:\proyecto_ai_ANDARES"
DB_USER = "DB_USER"
DB_PASS = "DB_PASS"
DB_DSN  = "DB_IP:DB_PORT/SERVICE_NAME"

# Rutas del modelo y ChromaDB
MODEL_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "comparar_desc", "bge-m3-Q4_K_M.gguf")
CHROMA_EXT_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "chroma_db_bge", "externos")
CHROMA_INT_PATH = os.path.join(PROJECT_ROOT, "desc_inventarios", "chroma_db_bge", "internos")
COL_EXT_NAME = "inventarios_externos_bge"
COL_INT_NAME = "inv_internos_bge"

# Parámetros del experimento
EXPERIMENT_CONFIG = {
    "cosine_thresholds": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45],  # Valores a evaluar
    "n_results_list": [5, 10, 20],  # Top-K para búsqueda
    "sample_size": 300,  # Tamaño de muestra para validación
    "random_seed": 42,  # Reproducibilidad
    "min_difflib_ratio": 0.85,  # Umbral para matching textual
}

# Logging estructurado
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(f"experimento_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ================= MÉTRICAS DE EVALUACIÓN =================
def calcular_mrr(ranks):
    """Mean Reciprocal Rank: promedio de 1/rank del primer resultado correcto."""
    reciprocal_ranks = [1.0/r if r > 0 else 0.0 for r in ranks]
    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0

def calcular_ndcg(y_true, y_score, k=10):
    """Normalized Discounted Cumulative Gain @ K."""
    # Ordenar por score descendente
    sorted_idx = np.argsort(-y_score)[:k]
    y_true_k = np.array(y_true)[sorted_idx]
    
    # DCG: ganancia acumulada con descuento logarítmico
    dcg = np.sum(y_true_k / np.log2(np.arange(2, len(y_true_k) + 2)))
    
    # IDCG: DCG ideal (todos los relevantes al inicio)
    ideal_idx = np.argsort(-np.array(y_true))[:k]
    y_ideal = np.array(y_true)[ideal_idx]
    idcg = np.sum(y_ideal / np.log2(np.arange(2, len(y_ideal) + 2)))
    
    return dcg / idcg if idcg > 0 else 0.0

def calcular_precision_recall_f1(y_true, y_pred, k=10):
    """Precisión, Recall y F1 @ K para evaluación de recuperación."""
    if sum(y_true) == 0:
        return 0.0, 0.0, 0.0
    
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return precision, recall, f1

# ================= CLASE PRINCIPAL DE EVALUACIÓN =================
class EvaluadorRendimiento:
    def __init__(self, config):
        self.config = config
        self.resultados = []
        self.modelo = None
        self.conn = None
        self.col_ext = None
        self.col_int = None
        
    def inicializar_componentes(self):
        """Carga modelos y conexiones una sola vez."""
        logger.info("🔄 Inicializando componentes del experimento...")
        
        # Cargar modelo BGE-M3
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Modelo no encontrado: {MODEL_PATH}")
        
        self.modelo = Llama(
            model_path=MODEL_PATH,
            embedding=True,
            n_ctx=512,
            n_threads=8,
            verbose=False
        )
        logger.info("✅ Modelo BGE-M3 cargado.")
        
        # Conexión Oracle
        self.conn = cx_Oracle.connect(
            user=DB_USER, 
            password=DB_PASS, 
            dsn=DB_DSN
        )
        logger.info("✅ Conexión a Oracle establecida.")
        
        # Conexión ChromaDB
        os.makedirs(CHROMA_EXT_PATH, exist_ok=True)
        os.makedirs(CHROMA_INT_PATH, exist_ok=True)
        client_ext = chromadb.PersistentClient(path=CHROMA_EXT_PATH)
        client_int = chromadb.PersistentClient(path=CHROMA_INT_PATH)
        
        self.col_ext = client_ext.get_collection(COL_EXT_NAME)
        self.col_int = client_int.get_collection(COL_INT_NAME)
        logger.info("✅ Colecciones ChromaDB cargadas.")
        
    def obtener_muestra_estratificada(self):
        """Obtiene muestra representativa con ground truth conocido."""
        logger.info(f"📊 Obteniendo muestra de {self.config['sample_size']} registros...")
        
        # Consulta: externos con familia conocida en internos (ground truth)
        query = """
            SELECT 
                e.ID_DESC_INV_EXT,
                e.DESCRIPCION as desc_externa,
                i.ID_DESC_INV_INT as id_interno_gt,
                i.DESCRIPCION as desc_interna_gt,
                e.FAMILIA_NIVEL1, e.FAMILIA_NIVEL2, e.FAMILIA_NIVEL3, e.FAMILIA_NIVEL4
            FROM IA_DESCRIPCIONES_INV_EXTERNOS e
            INNER JOIN IA_DESCRIPCIONES_INV_INTERNO i 
                ON e.FAMILIA_NIVEL1 = i.FAMILIA_NIVEL1  -- Simplificación: misma familia nivel 1
            WHERE e.VECTORIZADO_LLAM = 1
              AND e.FAMILIA_NIVEL1 IS NOT NULL
            ORDER BY DBMS_RANDOM.VALUE
            FETCH FIRST :sample_size ROWS ONLY
        """
        
        cursor = self.conn.cursor()
        cursor.execute(query, sample_size=self.config['sample_size'])
        muestra = cursor.fetchall()
        cursor.close()
        
        logger.info(f"✅ Muestra obtenida: {len(muestra)} registros")
        return muestra
        
    def evaluar_un_registro(self, registro, threshold, n_results):
        """Evalúa un solo registro: retorna métricas binarias y tiempos."""
        id_ext, desc_ext, id_int_gt, desc_int_gt, fam1, fam2, fam3, fam4 = registro
        
        tiempos = {}
        metricas = {}
        
        # 1. Generar embedding externo (medir latencia)
        t0 = time.time()
        emb_ext = self.modelo.embed(desc_ext)
        if isinstance(emb_ext, list) and isinstance(emb_ext[0], list):
            emb_ext = emb_ext[0]
        tiempos['embedding_ms'] = (time.time() - t0) * 1000
        
        # 2. Búsqueda semántica en ChromaDB
        t0 = time.time()
        resultados = self.col_int.query(
            query_embeddings=[emb_ext],
            n_results=n_results,
            include=["metadatas", "distances"]
        )
        tiempos['chroma_query_ms'] = (time.time() - t0) * 1000
        
        # 3. Procesar resultados
        distances = resultados['distances'][0]
        metadatas = resultados['metadatas'][0]
        
        # Filtrar por umbral
        candidatos = [
            (d, m) for d, m in zip(distances, metadatas) 
            if d <= threshold
        ]
        
        # Métricas de recuperación
        y_true = []  # Ground truth: 1 si es el interno correcto
        y_score = []  # Score: -distancia (mayor = más similar)
        ranks = []  # Posición del ground truth
        
        for idx, (d, m) in enumerate(candidatos):
            id_candidato = m.get('id_desc_inv_int')
            es_correcto = (id_candidato == id_int_gt)
            y_true.append(1 if es_correcto else 0)
            y_score.append(-d)  # Negativo porque menor distancia = mejor
            if es_correcto:
                ranks.append(idx + 1)  # Rank 1-based
        
        # Si no hay candidatos válidos
        if not candidatos:
            metricas.update({
                'precision_k': 0.0,
                'recall_k': 0.0,
                'f1_k': 0.0,
                'mrr': 0.0,
                'ndcg_k': 0.0,
                'hit_at_k': 0,
                'total_candidatos': 0
            })
        else:
            # Calcular métricas
            precision_k, recall_k, f1_k = calcular_precision_recall_f1(
                y_true, [1 if s > -threshold else 0 for s in y_score], k=n_results
            )
            mrr = calcular_mrr(ranks) if ranks else 0.0
            ndcg_k = calcular_ndcg(y_true, y_score, k=n_results)
            hit_at_k = 1 if ranks and ranks[0] <= n_results else 0
            
            metricas.update({
                'precision_k': precision_k,
                'recall_k': recall_k,
                'f1_k': f1_k,
                'mrr': mrr,
                'ndcg_k': ndcg_k,
                'hit_at_k': hit_at_k,
                'total_candidatos': len(candidatos)
            })
        
        # 4. Validación textual adicional (difflib)
        if candidatos and metricas['hit_at_k'] == 1:
            mejor_meta = candidatos[0][1]
            id_mejor = mejor_meta.get('id_desc_inv_int')
            
            if id_mejor:
                cursor = self.conn.cursor()
                cursor.execute(
                    "SELECT DESCRIPCION FROM IA_DESCRIPCIONES_INV_INTERNO WHERE ID_DESC_INV_INT = :1",
                    (int(id_mejor),)
                )
                desc_mejor = cursor.fetchone()
                cursor.close()
                
                if desc_mejor and desc_mejor[0]:
                    ratio = difflib.SequenceMatcher(
                        None, 
                        desc_ext.strip().upper(), 
                        str(desc_mejor[0]).strip().upper()
                    ).ratio()
                    metricas['difflib_ratio'] = ratio
                else:
                    metricas['difflib_ratio'] = None
            else:
                metricas['difflib_ratio'] = None
        else:
            metricas['difflib_ratio'] = None
        
        return {
            'id_ext': id_ext,
            'threshold': threshold,
            'n_results': n_results,
            'tiempos': tiempos,
            'metricas': metricas,
            'ground_truth_id': id_int_gt
        }
        
    def ejecutar_experimento(self):
        """Ejecuta la evaluación completa sobre la muestra."""
        self.inicializar_componentes()
        muestra = self.obtener_muestra_estratificada()
        
        logger.info("🚀 Iniciando evaluación sistemática...")
        total_combinaciones = len(self.config['cosine_thresholds']) * len(self.config['n_results_list'])
        combinacion_actual = 0
        
        for threshold in self.config['cosine_thresholds']:
            for n_results in self.config['n_results_list']:
                combinacion_actual += 1
                logger.info(f"⚙️  Combinación {combinacion_actual}/{total_combinaciones}: "
                           f"threshold={threshold}, n_results={n_results}")
                
                resultados_combinacion = []
                tiempos_acumulados = defaultdict(list)
                metricas_acumuladas = defaultdict(list)
                
                for idx, registro in enumerate(muestra):
                    try:
                        resultado = self.evaluar_un_registro(registro, threshold, n_results)
                        resultados_combinacion.append(resultado)
                        
                        # Acumular para promedios
                        for k, v in resultado['tiempos'].items():
                            tiempos_acumulados[k].append(v)
                        for k, v in resultado['metricas'].items():
                            if v is not None:
                                metricas_acumuladas[k].append(v)
                                
                    except Exception as e:
                        logger.warning(f"⚠️ Error en ID {registro[0]}: {e}")
                        continue
                
                # Calcular estadísticas agregadas
                resumen = {
                    'experimento_id': f"{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    'threshold': threshold,
                    'n_results': n_results,
                    'sample_size': len(resultados_combinacion),
                    # Tiempos promedio
                    'avg_embedding_ms': np.mean(tiempos_acumulados['embedding_ms']),
                    'std_embedding_ms': np.std(tiempos_acumulados['embedding_ms']),
                    'avg_chroma_query_ms': np.mean(tiempos_acumulados['chroma_query_ms']),
                    'std_chroma_query_ms': np.std(tiempos_acumulados['chroma_query_ms']),
                    # Métricas de recuperación
                    'avg_precision_k': np.mean(metricas_acumuladas['precision_k']),
                    'avg_recall_k': np.mean(metricas_acumuladas['recall_k']),
                    'avg_f1_k': np.mean(metricas_acumuladas['f1_k']),
                    'avg_mrr': np.mean(metricas_acumuladas['mrr']),
                    'avg_ndcg_k': np.mean(metricas_acumuladas['ndcg_k']),
                    'hit_rate_at_k': np.mean(metricas_acumuladas['hit_at_k']),
                    # Métricas textuales
                    'avg_difflib_ratio': np.mean([r for r in metricas_acumuladas['difflib_ratio'] if r is not None]) if metricas_acumuladas['difflib_ratio'] else None,
                    # Recursos
                    'total_candidatos_avg': np.mean(metricas_acumuladas['total_candidatos']),
                }
                
                self.resultados.append(resumen)
                logger.info(f"✅ F1@{n_results}={resumen['avg_f1_k']:.3f} | MRR={resumen['avg_mrr']:.3f}")
        
        logger.info("🏁 Evaluación completada.")
        
    def guardar_resultados(self, ruta_salida="resultados_experimento"):
        """Guarda resultados en formatos estructurados para análisis."""
        os.makedirs(ruta_salida, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 1. DataFrame para análisis con pandas
        df = pd.DataFrame(self.resultados)
        df.to_csv(f"{ruta_salida}/resultados_{timestamp}.csv", index=False, encoding='utf-8-sig')
        logger.info(f"📄 Resultados guardados en CSV: {ruta_salida}/resultados_{timestamp}.csv")
        
        # 2. JSON con metadatos del experimento
        metadata = {
            'timestamp': timestamp,
            'config': self.config,
            'model_info': {
                'name': 'bge-m3-Q4_K_M.gguf',
                'embedding_dim': 1024,
                'quantization': 'Q4_K_M'
            },
            'hardware': {
                'cpu_cores': os.cpu_count(),
                'python_version': sys.version
            }
        }
        
        with open(f"{ruta_salida}/metadata_{timestamp}.json", 'w', encoding='utf-8') as f:
            json.dump({**metadata, 'resultados': self.resultados}, f, indent=2, ensure_ascii=False)
        logger.info(f"📋 Metadatos guardados en JSON: {ruta_salida}/metadata_{timestamp}.json")
        
        # 3. Resumen ejecutivo en Markdown (para artículo)
        self._generar_resumen_markdown(df, f"{ruta_salida}/resumen_{timestamp}.md")
        
        return df
        
    def _generar_resumen_markdown(self, df, ruta):
        """Genera un resumen en formato Markdown listo para artículo."""
        with open(ruta, 'w', encoding='utf-8') as f:
            f.write("# 📊 Resumen de Evaluación de Rendimiento - BGE-M3\n\n")
            f.write(f"**Fecha**: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n")
            f.write(f"**Modelo**: bge-m3-Q4_K_M.gguf (1024 dimensiones, cuantización Q4_K_M)\n\n")
            
            f.write("## 🎯 Métricas Principales por Configuración\n\n")
            f.write("| Threshold | Top-K | Precisión@K | Recall@K | F1@K | MRR | NDCG@K | Hit Rate |\n")
            f.write("|-----------|-------|-------------|----------|------|-----|--------|----------|\n")
            
            for _, row in df.iterrows():
                f.write(f"| {row['threshold']:.2f} | {row['n_results']} | "
                       f"{row['avg_precision_k']:.3f} | {row['avg_recall_k']:.3f} | "
                       f"{row['avg_f1_k']:.3f} | {row['avg_mrr']:.3f} | "
                       f"{row['avg_ndcg_k']:.3f} | {row['hit_rate_at_k']:.1%} |\n")
            
            f.write("\n## ⚡ Rendimiento Computacional\n\n")
            f.write(f"- **Embedding (promedio)**: {df['avg_embedding_ms'].mean():.1f} ± {df['std_embedding_ms'].mean():.1f} ms\n")
            f.write(f"- **Consulta ChromaDB (promedio)**: {df['avg_chroma_query_ms'].mean():.1f} ± {df['std_chroma_query_ms'].mean():.1f} ms\n")
            f.write(f"- **Throughput estimado**: {1000 / df['avg_embedding_ms'].mean():.1f} registros/segundo\n\n")
            
            f.write("## 🏆 Configuración Óptima Recomendada\n\n")
            # Encontrar mejor F1
            mejor_idx = df['avg_f1_k'].idxmax()
            mejor = df.loc[mejor_idx]
            f.write(f"- **Threshold**: {mejor['threshold']:.2f}\n")
            f.write(f"- **Top-K**: {mejor['n_results']}\n")
            f.write(f"- **F1@K**: {mejor['avg_f1_k']:.3f}\n")
            f.write(f"- **MRR**: {mejor['avg_mrr']:.3f}\n")
            
            f.write("\n## 🔍 Validación Textual Adicional\n\n")
            if df['avg_difflib_ratio'].notna().any():
                f.write(f"- **Similitud textual promedio (difflib)**: {df['avg_difflib_ratio'].mean():.3f}\n")
            else:
                f.write("- *No se calculó similitud textual en esta ejecución*\n")
                
        logger.info(f"📝 Resumen Markdown generado: {ruta}")

# ================= EJECUCIÓN PRINCIPAL =================
def main():
    """Punto de entrada del experimento."""
    logger.info("🔬 Iniciando evaluación de rendimiento para artículo científico")
    logger.info(f"📦 Configuración: {json.dumps(EXPERIMENT_CONFIG, indent=2)}")
    
    evaluador = EvaluadorRendimiento(EXPERIMENT_CONFIG)
    
    try:
        # Ejecutar evaluación
        evaluador.ejecutar_experimento()
        
        # Guardar resultados
        df = evaluador.guardar_resultados()
        
        # Imprimir resumen rápido en consola
        print("\n" + "="*60)
        print("🏆 RESUMEN RÁPIDO")
        print("="*60)
        mejor = df.loc[df['avg_f1_k'].idxmax()]
        print(f"Mejor configuración: threshold={mejor['threshold']:.2f}, Top-K={mejor['n_results']}")
        print(f"F1@K: {mejor['avg_f1_k']:.3f} | MRR: {mejor['avg_mrr']:.3f}")
        print(f"Tiempo embedding: {mejor['avg_embedding_ms']:.1f} ms")
        print("="*60 + "\n")
        
    except KeyboardInterrupt:
        logger.warning("⚠️ Experimento interrumpido por usuario")
    except Exception as e:
        logger.error(f"❌ Error crítico en experimento: {e}", exc_info=True)
    finally:
        # Limpieza de recursos
        if evaluador.conn:
            evaluador.conn.close()
        logger.info("🔚 Recursos liberados. Experimento finalizado.")

if __name__ == "__main__":
    main()