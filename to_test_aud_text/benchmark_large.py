"""
benchmark_large.py
Benchmark script for Whisper large model (multilingual) in Spanish.
Measures: transcription time, CPU usage, memory consumption,
audio duration, thread count, and chunking (15-min fragmentation).

Results are saved as CSV with all metrics.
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
THREAD_CONFIGS = [1, 2, 4, 6, 8, 12, 16]  # Adjust based on your CPU cores

# Audio durations to test (in seconds)
DURACIONES_AUDIO = [10, 30, 60, 120, 300, 600]  # 10s to 10min

# Whether to test with 15-min chunking
TEST_CHUNKING = [True, False]

# ============================================================================
# SYSTEM INFORMATION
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
    """
    Generates a pink noise test audio file using ffmpeg.
    Returns the path to the generated file.
    """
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
        
        # Start monitoring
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
    """
    Transcribes an audio file using whisper_parallel_cpu.
    """
    import whisper_parallel_cpu
    if num_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
    text = whisper_parallel_cpu.transcribe(filepath, model=MODELO)
    return text

@measure_resources
def transcribe_with_chunking(filepath, num_threads=0, chunk_size=900):
    """
    Transcribes an audio file by splitting it into 15-min chunks.
    Simulates the worker's behavior.
    """
    import whisper_parallel_cpu
    from pydub import AudioSegment
    
    if num_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
    
    # Split audio into chunks
    audio = AudioSegment.from_file(filepath)
    duration_ms = len(audio)
    chunk_ms = chunk_size * 1000
    chunks = []
    
    for i, start in enumerate(range(0, duration_ms, chunk_ms)):
        end = min(start + chunk_ms, duration_ms)
        chunk = audio[start:end]
        temp_path = os.path.join(tempfile.gettempdir(), f"chunk_{i}.wav")
        chunk.export(temp_path, format="wav")
        chunks.append(temp_path)
    
    # Transcribe each chunk
    full_text = ""
    for i, chunk_path in enumerate(chunks):
        text = whisper_parallel_cpu.transcribe(chunk_path, model=MODELO)
        full_text += f"\n--- Chunk {i+1} ---\n{text}"
        os.remove(chunk_path)  # Clean up
    
    return full_text

# ============================================================================
# MAIN BENCHMARK RUNNER
# ============================================================================
def run_benchmark():
    """Runs all benchmark tests and saves results."""
    print("=" * 70)
    print("🚀 WHISPER LARGE BENCHMARK (Spanish)")
    print("=" * 70)
    
    # System info
    sys_info = get_system_info()
    print(f"\n💻 System:")
    print(f"   CPU: {sys_info['cpu_count']} logical, {sys_info['cpu_count_physical']} physical")
    print(f"   RAM: {sys_info['ram_total_gb']} GB total, {sys_info['ram_available_gb']} GB available")
    print(f"   OS: {sys_info['os']}")
    print(f"   Python: {sys_info['python_version']}")
    
    # Results storage
    results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Test each audio duration
    for duration in DURACIONES_AUDIO:
        print(f"\n📁 Testing audio: {duration}s")
        audio_path = generate_test_audio(duration)
        
        # Test each thread configuration
        for threads in THREAD_CONFIGS:
            label = "auto" if threads == 0 else str(threads)
            
            # Test without chunking
            print(f"   Threads: {label:4} | No chunking", end=" ", flush=True)
            try:
                result = transcribe_audio(audio_path, threads)
                results.append({
                    "duration_sec": duration,
                    "threads": threads,
                    "chunked": False,
                    "time_sec": round(result["time_sec"], 2),
                    "cpu_avg": round(result["cpu_avg"], 1),
                    "cpu_max": round(result["cpu_max"], 1),
                    "mem_mb": round(result["mem_mb"], 0),
                    "mem_peak_mb": round(result["mem_peak_mb"], 0)
                })
                print(f"✅ {result['time_sec']:.2f}s | {result['mem_mb']:.0f}MB")
            except Exception as e:
                print(f"❌ Error: {str(e)[:50]}")
            
            # Test with chunking (only for audio > 15 min)
            if duration >= 900 and TEST_CHUNKING:
                print(f"   Threads: {label:4} | With chunking", end=" ", flush=True)
                try:
                    result = transcribe_with_chunking(audio_path, threads)
                    results.append({
                        "duration_sec": duration,
                        "threads": threads,
                        "chunked": True,
                        "time_sec": round(result["time_sec"], 2),
                        "cpu_avg": round(result["cpu_avg"], 1),
                        "cpu_max": round(result["cpu_max"], 1),
                        "mem_mb": round(result["mem_mb"], 0),
                        "mem_peak_mb": round(result["mem_peak_mb"], 0)
                    })
                    print(f"✅ {result['time_sec']:.2f}s | {result['mem_mb']:.0f}MB")
                except Exception as e:
                    print(f"❌ Error: {str(e)[:50]}")
    
    # Save results to CSV
    csv_path = os.path.join(RUTA_RESULTADOS, f"benchmark_large_{timestamp}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ["duration_sec", "threads", "chunked", "time_sec", "cpu_avg", "cpu_max", "mem_mb", "mem_peak_mb"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n📊 Results saved to: {csv_path}")
    
    # Save summary
    summary = {
        "timestamp": timestamp,
        "system": sys_info,
        "model": MODELO,
        "thread_configs": THREAD_CONFIGS,
        "audio_durations": DURACIONES_AUDIO,
        "results": results
    }
    json_path = os.path.join(RUTA_RESULTADOS, f"benchmark_large_{timestamp}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"📊 Summary saved to: {json_path}")
    
    # Print quick summary
    print("\n" + "=" * 70)
    print("📈 QUICK SUMMARY (best time per duration)")
    print("=" * 70)
    df = pd.DataFrame(results)
    best_times = df.groupby('duration_sec')['time_sec'].min().sort_index()
    for dur, t in best_times.items():
        print(f"   {dur:4}s -> {t:.2f}s (best configuration)")
    
    return csv_path, json_path

# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    import pandas as pd  # Import here to avoid dependency for all users
    run_benchmark()