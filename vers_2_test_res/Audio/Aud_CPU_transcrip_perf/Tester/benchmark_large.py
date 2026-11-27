"""
benchmark_large.py
Benchmark script for Whisper large model (multilingual) in Spanish.
Measures: transcription time, CPU usage, memory consumption,
audio duration, thread count, and chunking (15-min fragmentation).

Results are saved incrementally to CSV after each test, allowing resume
after interruption.
"""

import os
import time
import psutil
import subprocess
import csv
import json
import tempfile
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================
RUTA_BASE = r"X:\proyecto_ai_ANDARES"
RUTA_MODELOS = os.path.join(RUTA_BASE, "tex_audio", "models")
RUTA_AUDIOS = os.path.join(RUTA_BASE, "tex_audio", "benchmark_audios")
RUTA_RESULTADOS = os.path.join(RUTA_BASE, "tex_audio", "benchmark_results")
os.makedirs(RUTA_AUDIOS, exist_ok=True)
os.makedirs(RUTA_RESULTADOS, exist_ok=True)

# Model to test (only "large" is available, using ggml-large-v3.bin)
MODELO = "large"

# Thread configurations to test (0 = auto-detect all cores)
THREAD_CONFIGS = [1, 2, 4, 6, 8, 12, 16]

# Audio durations to test (in seconds)
DURACIONES_AUDIO = [10, 30, 60, 120, 300, 600, 1200, 3600]  # 10s to 60min

# Whether to test with 15-min chunking
TEST_CHUNKING = [True, False]

# Archivo de checkpoint para reanudar
CHECKPOINT_FILE = os.path.join(RUTA_RESULTADOS, "benchmark_checkpoint.json")

# ============================================================================
# FUNCIONES DE CHECKPOINT
# ============================================================================
def load_checkpoint():
    """Carga el estado guardado de ejecuciones anteriores."""
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {"completed": []}
    return {"completed": []}

def save_checkpoint(checkpoint):
    """Guarda el estado actual de ejecución."""
    with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
        json.dump(checkpoint, f, indent=2)

def load_existing_results():
    """Carga los resultados ya guardados en el CSV."""
    csv_files = [f for f in os.listdir(RUTA_RESULTADOS) if f.startswith("benchmark_large_") and f.endswith(".csv")]
    if csv_files:
        # Tomar el más reciente
        latest = sorted(csv_files)[-1]
        df = pd.read_csv(os.path.join(RUTA_RESULTADOS, latest))
        return df, latest
    return None, None

def save_result_to_csv(result, results_df=None):
    """Guarda un resultado individual en el CSV, creándolo si no existe."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(RUTA_RESULTADOS, f"benchmark_large_{timestamp}.csv")
    
    # Si ya existe un CSV, usarlo; si no, crear uno nuevo
    if results_df is None:
        results_df = pd.DataFrame()
    
    # Agregar nuevo resultado
    new_row = pd.DataFrame([result])
    results_df = pd.concat([results_df, new_row], ignore_index=True)
    
    # Guardar
    results_df.to_csv(csv_path, index=False, encoding='utf-8')
    return results_df, csv_path

# ============================================================================
# FUNCIONES EXISTENTES (sin cambios)
# ============================================================================
def get_system_info():
    """Returns hardware and OS information."""
    return {
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "os": os.name,
        "python_version": __import__("sys").version
    }

def generate_test_audio(duration_sec, sample_rate=16000):
    """Generates a pink noise test audio file using ffmpeg."""
    filename = f"test_audio_{duration_sec}s.wav"
    filepath = os.path.join(RUTA_AUDIOS, filename)
    if os.path.exists(filepath):
        return filepath
    print(f"   Generating {duration_sec}s test audio...", end=" ")
    cmd = [
        'ffmpeg', '-f', 'lavfi', '-i', f'anoisesrc=d={duration_sec}:r={sample_rate}:c=0',
        '-acodec', 'pcm_s16le', '-ar', str(sample_rate), '-ac', '1',
        '-y', filepath
    ]
    subprocess.run(cmd, check=True, capture_output=True, shell=True)
    print("Done")
    return filepath

def measure_resources(func):
    """Decorator to measure CPU and memory usage."""
    def wrapper(*args, **kwargs):
        process = psutil.Process()
        cpu_samples = []
        mem_samples = []
        
        for _ in range(5):
            cpu_samples.append(process.cpu_percent(interval=0.1))
            mem_samples.append(process.memory_info().rss / (1024**2))
        
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        
        for _ in range(5):
            cpu_samples.append(process.cpu_percent(interval=0.1))
            mem_samples.append(process.memory_info().rss / (1024**2))
        
        return {
            "result": result,
            "time_sec": end - start,
            "cpu_avg": np.mean(cpu_samples),
            "cpu_max": np.max(cpu_samples),
            "mem_mb": mem_samples[-1],
            "mem_peak_mb": process.memory_info().peak_wset / (1024**2) if hasattr(process.memory_info(), 'peak_wset') else mem_samples[-1]
        }
    return wrapper

@measure_resources
def transcribe_audio(filepath, num_threads=0):
    """Transcribes an audio file using whisper_parallel_cpu."""
    import whisper_parallel_cpu
    if num_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
    text = whisper_parallel_cpu.transcribe(filepath, model=MODELO)
    return text

@measure_resources
def transcribe_with_chunking(filepath, num_threads=0, chunk_size=900):
    """Transcribes an audio file by splitting it into chunks using ffmpeg directly."""
    import whisper_parallel_cpu
    import subprocess
    
    if num_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
    
    # Obtener duración con ffprobe
    cmd_duration = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                    '-of', 'default=noprint_wrappers=1:nokey=1', filepath]
    result = subprocess.run(cmd_duration, capture_output=True, text=True, shell=True)
    duration_sec = float(result.stdout.strip())
    
    # Crear chunks con ffmpeg
    chunks = []
    num_chunks = int(duration_sec // chunk_size) + (1 if duration_sec % chunk_size > 0 else 0)
    
    for i in range(num_chunks):
        start = i * chunk_size
        temp_path = os.path.join(tempfile.gettempdir(), f"chunk_{i}.wav")
        cmd = ['ffmpeg', '-i', filepath, '-ss', str(start), '-t', str(chunk_size),
               '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', '-y', temp_path]
        subprocess.run(cmd, check=True, capture_output=True, shell=True)
        chunks.append(temp_path)
    
    # Transcribir cada chunk
    full_text = ""
    for i, chunk_path in enumerate(chunks):
        text = whisper_parallel_cpu.transcribe(chunk_path, model=MODELO)
        full_text += f"\n--- Chunk {i+1} ---\n{text}"
        os.remove(chunk_path)
    
    return full_text

# ============================================================================
# MAIN BENCHMARK RUNNER (CON CHECKPOINT Y REANUDACIÓN)
# ============================================================================
def run_benchmark():
    """Runs all benchmark tests with checkpoint and resume support."""
    print("=" * 70)
    print("🚀 WHISPER LARGE BENCHMARK (Spanish) - WITH RESUME SUPPORT")
    print("=" * 70)
    
    # Cargar checkpoint y resultados existentes
    checkpoint = load_checkpoint()
    completed_tests = set(tuple(t) for t in checkpoint.get("completed", []))
    results_df, existing_csv = load_existing_results()
    if results_df is not None:
        print(f"📂 Found existing results: {existing_csv} ({len(results_df)} tests)")
        # Agregar los tests ya completados al checkpoint
        for _, row in results_df.iterrows():
            key = (int(row['duration_sec']), int(row['threads']), bool(row['chunked']))
            completed_tests.add(key)
        checkpoint["completed"] = list(completed_tests)
        save_checkpoint(checkpoint)
    
    # System info
    sys_info = get_system_info()
    print(f"\n💻 System:")
    print(f"   CPU: {sys_info['cpu_count']} logical, {sys_info['cpu_count_physical']} physical")
    print(f"   RAM: {sys_info['ram_total_gb']} GB total, {sys_info['ram_available_gb']} GB available")
    
    # Contadores
    total_tests = 0
    skipped_tests = 0
    new_tests = 0
    
    # Generar lista de todas las combinaciones
    all_tests = []
    for duration in DURACIONES_AUDIO:
        for threads in THREAD_CONFIGS:
            # Sin chunking
            all_tests.append((duration, threads, False))
            # Con chunking (solo para audio > 15 min)
            if duration >= 900:
                all_tests.append((duration, threads, True))
    
    total_tests = len(all_tests)
    print(f"\n📊 Total tests: {total_tests}")
    print(f"   Already completed: {len(completed_tests)}")
    print(f"   Remaining: {total_tests - len(completed_tests)}")
    
    if len(completed_tests) == total_tests:
        print("\n✅ All tests already completed! Nothing to do.")
        return
    
    # Ejecutar pruebas pendientes
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(RUTA_RESULTADOS, f"benchmark_progress_{timestamp}.log")
    
    for idx, (duration, threads, chunked) in enumerate(all_tests, 1):
        key = (duration, threads, chunked)
        if key in completed_tests:
            skipped_tests += 1
            continue
        
        print(f"\n📁 Test {idx}/{total_tests}: {duration}s | Threads: {threads} | Chunked: {chunked}")
        
        try:
            audio_path = generate_test_audio(duration)
            label = "auto" if threads == 0 else str(threads)
            
            # Ejecutar transcripción
            if chunked:
                result = transcribe_with_chunking(audio_path, threads)
                chunked_str = "Yes"
            else:
                result = transcribe_audio(audio_path, threads)
                chunked_str = "No"
            
            # Guardar resultado
            test_result = {
                "duration_sec": duration,
                "threads": threads,
                "chunked": chunked,
                "time_sec": round(result["time_sec"], 2),
                "cpu_avg": round(result["cpu_avg"], 1),
                "cpu_max": round(result["cpu_max"], 1),
                "mem_mb": round(result["mem_mb"], 0),
                "mem_peak_mb": round(result["mem_peak_mb"], 0)
            }
            
            # Guardar en CSV (incremental)
            results_df, csv_path = save_result_to_csv(test_result, results_df)
            print(f"   ✅ {result['time_sec']:.2f}s | {result['mem_mb']:.0f}MB | Saved to CSV")
            
            # Actualizar checkpoint
            completed_tests.add(key)
            checkpoint["completed"] = list(completed_tests)
            save_checkpoint(checkpoint)
            new_tests += 1
            
            # Registrar en log
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | OK | {duration}s | {threads} thr | chunked={chunked} | {result['time_sec']:.2f}s\n")
            
        except Exception as e:
            print(f"   ❌ Error: {str(e)[:100]}")
            # Registrar error en log
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | ERROR | {duration}s | {threads} thr | {str(e)[:100]}\n")
            # No marcar como completado, se reintentará en la próxima ejecución
            continue
    
    # Resumen final
    print("\n" + "=" * 70)
    print("📈 BENCHMARK COMPLETED (or interrupted)")
    print("=" * 70)
    print(f"   Total tests: {total_tests}")
    print(f"   Completed before: {skipped_tests}")
    print(f"   Newly completed: {new_tests}")
    print(f"   Remaining: {total_tests - len(completed_tests)}")
    print(f"\n📂 Results saved to: {csv_path}")
    print(f"📂 Progress log: {log_file}")
    print(f"📂 Checkpoint: {CHECKPOINT_FILE}")
    
    # Resumen rápido de los mejores tiempos
    if results_df is not None:
        print("\n📊 Quick summary (best time per duration):")
        best_times = results_df.groupby('duration_sec')['time_sec'].min().sort_index()
        for dur, t in best_times.items():
            print(f"   {dur:4}s -> {t:.2f}s (best configuration)")
    
    return csv_path

# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    import pandas as pd
    run_benchmark()