# -*- coding: utf-8 -*-
"""
eval_commonvoice.py
Evaluates transcription quality (WER) using Common Voice 27.0 (Spanish) - LOCAL.
With checkpoint support to resume after interruptions.

Requires: whisper_parallel_cpu, jiwer, pandas, numpy, ffmpeg
"""

import os
import time
import json
import subprocess
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from jiwer import wer
import whisper_parallel_cpu

# ============================================================================
# CONFIGURATION
# ============================================================================
# Carpeta dedicada para resultados y checkpoints de esta evaluación
RUTA_RESULTADOS = r"X:\proyecto_ai_ANDARES\tex_audio\benchmark_results\transc"
os.makedirs(RUTA_RESULTADOS, exist_ok=True)

# Ruta base del corpus Common Voice local
CV_BASE_PATH = Path(r"X:\proyecto_ai_ANDARES\tex_audio\common_voice\cv-corpus-27.0-2026-09-11\es")

# Modelo a usar
MODELO = "large"

# Número de muestras a evaluar
LIMITE_AUDIOS = 100

# Archivos de checkpoint y resultados
CHECKPOINT_FILE = os.path.join(RUTA_RESULTADOS, "commonvoice_checkpoint.json")
RESULTS_CSV = os.path.join(RUTA_RESULTADOS, "commonvoice_wer_results.csv")

# ============================================================================
# FUNCIONES DE CHECKPOINT
# ============================================================================
def load_checkpoint():
    """Carga el estado guardado de ejecuciones anteriores."""
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {"processed_ids": [], "results": []}
    return {"processed_ids": [], "results": []}

def save_checkpoint(checkpoint):
    """Guarda el estado actual de ejecución."""
    with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
        json.dump(checkpoint, f, indent=2, ensure_ascii=False)

def save_results_incremental(results):
    """Guarda los resultados acumulados en CSV después de cada muestra."""
    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False, encoding='utf-8')

# ============================================================================
# FUNCIONES DE AUDIO Y TRANSCRIPCIÓN
# ============================================================================
def cargar_dataset_local():
    """Carga el dataset Common Voice desde archivos locales."""
    print(f"🔄 Cargando dataset desde: {CV_BASE_PATH}")
    tsv_path = CV_BASE_PATH / "test.tsv"
    if not tsv_path.exists():
        print(f"❌ No se encontró el archivo: {tsv_path}")
        return None
    try:
        df = pd.read_csv(tsv_path, sep='\t', dtype=str)
        if 'path' not in df.columns or 'sentence' not in df.columns:
            print("❌ El TSV no tiene las columnas esperadas ('path', 'sentence')")
            return None
        df = df[df['sentence'].notna() & (df['sentence'].str.strip() != '')]
        print(f"✅ Dataset cargado: {len(df)} muestras con transcripción")
        return df
    except Exception as e:
        print(f"❌ Error leyendo el dataset: {e}")
        return None

def descargar_audio_local(row):
    """Construye la ruta al audio local y convierte MP3 a WAV si es necesario."""
    audio_filename = row.get('path') if hasattr(row, 'get') else row['path']
    if not audio_filename:
        print("   ⚠️ Fila sin campo 'path', saltando.")
        return None
    ruta_mp3 = CV_BASE_PATH / "clips" / str(audio_filename)
    if not ruta_mp3.exists():
        print(f"   ⚠️ Audio no encontrado: {ruta_mp3}")
        return None
    if ruta_mp3.suffix.lower() == '.mp3':
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                ruta_wav = tmp.name
            cmd = ['ffmpeg', '-i', str(ruta_mp3), '-acodec', 'pcm_s16le',
                   '-ar', '16000', '-ac', '1', '-y', ruta_wav]
            subprocess.run(cmd, check=True, capture_output=True, shell=True)
            return ruta_wav
        except Exception as e:
            print(f"   ❌ Error convirtiendo MP3 a WAV: {e}")
            return None
    return str(ruta_mp3)

def transcribir_audio(ruta_audio, modelo=MODELO):
    """Transcribe un archivo de audio usando whisper_parallel_cpu."""
    try:
        texto = whisper_parallel_cpu.transcribe(ruta_audio, model=modelo)
        return texto.strip()
    except Exception as e:
        print(f"   ❌ Error durante la transcripción: {e}")
        return ""

def calcular_wer(texto_referencia, texto_hipotesis):
    """Calcula WER entre referencia e hipótesis."""
    if not texto_hipotesis:
        return 1.0
    try:
        return wer(texto_referencia, texto_hipotesis)
    except Exception as e:
        print(f"   ❌ Error calculando WER: {e}")
        return 1.0

# ============================================================================
# EVALUACIÓN CON CHECKPOINT
# ============================================================================
def evaluar_dataset_con_checkpoint(df, limite=100):
    """
    Evalúa WER para las primeras N muestras, con soporte para reanudar.
    """
    print(f"\n🔍 Evaluando {limite} muestras de audio (con checkpoint)...")
    print("=" * 60)
    
    # Cargar checkpoint
    checkpoint = load_checkpoint()
    processed_ids = set(checkpoint.get("processed_ids", []))
    resultados = checkpoint.get("results", [])
    
    if processed_ids:
        print(f"📂 Checkpoint encontrado: {len(processed_ids)} muestras ya procesadas.")
        print(f"   Reanudando desde la muestra {len(processed_ids) + 1}...")
    
    # Tomar solo las primeras `limite` filas
    df_sample = df.head(limite)
    total = len(df_sample)
    
    tiempos = [r["tiempo_seg"] for r in resultados]  # Recuperar tiempos previos
    wer_acumulado = sum(r["wer"] for r in resultados)  # Recuperar WER previo
    
    for idx, row in df_sample.iterrows():
        # Saltar si ya fue procesado
        if idx in processed_ids:
            continue
        
        print(f"\n📁 Audio {idx+1}/{total}")
        
        texto_referencia = row['sentence']
        print(f"   📝 Reference: {texto_referencia[:100]}...")
        
        try:
            ruta_audio = descargar_audio_local(row)
        except Exception as e:
            print(f"   ❌ Error obteniendo audio: {e}")
            continue
        
        if ruta_audio is None:
            print(f"   ⚠️ Audio no disponible, saltando.")
            continue
        
        # Transcribir
        inicio = time.time()
        texto_hipotesis = transcribir_audio(ruta_audio)
        fin = time.time()
        tiempo = fin - inicio
        tiempos.append(tiempo)
        
        # Calcular WER
        wer_actual = calcular_wer(texto_referencia, texto_hipotesis)
        wer_acumulado += wer_actual
        
        # Guardar resultado
        resultado = {
            "audio_id": int(idx),
            "referencia": texto_referencia,
            "hipotesis": texto_hipotesis,
            "wer": wer_actual,
            "tiempo_seg": tiempo
        }
        resultados.append(resultado)
        processed_ids.add(int(idx))
        
        print(f"   🎤 Hypothesis: {texto_hipotesis[:100]}...")
        print(f"   📊 WER: {wer_actual*100:.2f}%")
        print(f"   ⏱️ Time: {tiempo:.2f}s")
        
        # Limpiar WAV temporal
        if ruta_audio and ruta_audio.lower().endswith('.wav'):
            try:
                os.remove(ruta_audio)
            except Exception:
                pass
        
        # Guardar checkpoint y resultados incrementalmente
        checkpoint = {
            "processed_ids": list(processed_ids),
            "results": resultados
        }
        save_checkpoint(checkpoint)
        save_results_incremental(resultados)
        print(f"   💾 Checkpoint guardado ({len(processed_ids)}/{total} completados)")
    
    # Calcular métricas globales
    if resultados:
        wer_promedio = wer_acumulado / len(resultados)
        tiempo_promedio = np.mean(tiempos) if tiempos else 0
        wer_por_audio = [r["wer"] for r in resultados]
        
        print("\n" + "=" * 60)
        print("📊 GLOBAL RESULTS")
        print("=" * 60)
        print(f"   Total audio samples: {len(resultados)}")
        print(f"   Average WER: {wer_promedio*100:.2f}%")
        print(f"   Min WER: {min(wer_por_audio)*100:.2f}%")
        print(f"   Max WER: {max(wer_por_audio)*100:.2f}%")
        print(f"   Std deviation: {np.std(wer_por_audio)*100:.2f}%")
        print(f"   Average time per sample: {tiempo_promedio:.2f}s")
        print(f"   Total time: {sum(tiempos):.2f}s")
        
        # Guardar resumen final
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        resumen = {
            "timestamp": timestamp,
            "dataset": "Common Voice 27.0 (local)",
            "idioma": "es",
            "split": "test",
            "modelo": MODELO,
            "total_audios": len(resultados),
            "wer_promedio": wer_promedio,
            "wer_min": min(wer_por_audio),
            "wer_max": max(wer_por_audio),
            "wer_std": np.std(wer_por_audio),
            "tiempo_promedio": tiempo_promedio,
            "tiempo_total": sum(tiempos),
            "resultados": resultados
        }
        ruta_json = os.path.join(RUTA_RESULTADOS, f"commonvoice_wer_summary_{timestamp}.json")
        with open(ruta_json, "w", encoding="utf-8") as f:
            json.dump(resumen, f, indent=2, ensure_ascii=False)
        print(f"\n📂 Summary saved to: {ruta_json}")
        print(f"📂 Detailed results: {RESULTS_CSV}")
        
        return resultados, wer_promedio
    else:
        print("❌ No audio samples could be evaluated.")
        return None, None

# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("🚀 QUALITY EVALUATION WITH COMMON VOICE (SPANISH) - LOCAL")
    print("=" * 70)
    
    df = cargar_dataset_local()
    if df is None:
        print("❌ Failed to load dataset. Exiting...")
        exit(1)
    
    resultados, wer_promedio = evaluar_dataset_con_checkpoint(df, LIMITE_AUDIOS)
    
    if resultados:
        print("\n✅ Evaluation completed successfully.")
        print(f"📊 Final average WER: {wer_promedio*100:.2f}%")
    else:
        print("\n❌ Evaluation failed or produced no results.")