# ai_application
These are Python code snippets that apply LLM models to transcribe audio into text, and another application for standardizing descriptions. This is an initial, experimental code that is intended for evaluation. The code snippets, along with the corresponding evaluation methodologies, are included in this repository.

# AI Application Suite

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the experimental source code and evaluation methodologies for two artificial intelligence applications, developed as part of a research project. The goal is to provide a reproducible foundation for audio transcription and semantic standardization of inventory descriptions, with a focus on efficient execution in resource-constrained (CPU-only) environments.

## Repository Structure

The repository is organized into four main folders to facilitate navigation:

### 1. `aud_text/` - Audio-to-Text Transcription
Contains scripts for speech-to-text conversion using models like Whisper and Vosk.

*   **`worker_audio_texto.py`**: The main worker script that processes transcription tasks. It reads audio files, splits them into 15-minute chunks, selects the model (Whisper or Vosk), and updates the task status in the database.
*   **Dependencies**: `cx_Oracle`, `vosk`, `whisper_parallel_cpu`, `pydub`, `ffmpeg`.

### 2. `standar_descriptions/` - Semantic Description Standardization
Contains scripts to vectorize and standardize inventory descriptions using the BGE-M3 model.

*   **`embeddings_externas_bge.py`**: Generates and stores embeddings for external descriptions in ChromaDB.
*   **`embeddings_internas_bge.py`**: Generates and stores embeddings for internal (reference) descriptions in ChromaDB.
*   **`asignar_familias_bge.py`**: Compares external embeddings with internal ones using cosine similarity and assigns classification codes (families) to external descriptions that exceed the defined threshold.
*   **Dependencies**: `cx_Oracle`, `chromadb`, `llama_cpp`.

### 3. `to_test_aud_text/` - Audio Module Evaluation
Includes scripts designed to evaluate the performance and quality of the transcription module.

*   **`benchmark_large.py`**: Measures the impact of thread count, audio duration, and chunking on transcription time and resource usage (CPU, memory).
*   **`eval_commonvoice.py`**: Evaluates transcription quality by calculating the Word Error Rate (WER) on a sample from the Common Voice dataset (Spanish).

### 4. `to_test_standDesc/` - Standardization Module Evaluation
Contains the evaluation protocol for the description standardization system.

*   **`evaluate_semantic_pipeline.py`**: Implements a hyperparameter sweep (similarity threshold and top-K) and calculates standard Information Retrieval metrics (Precision@K, Recall@K, F1@K, MRR, NDCG, Hit Rate) to assess the classification system's performance.

## System Requirements

*   **Python**: Version 3.10 or higher.
*   **Operating System**: Tested on Windows, compatible with Linux and macOS.
*   **Recommended Hardware**: Designed for CPU-only execution (no GPU required). At least 8 GB of RAM is recommended.

## Installation and Initial Configuration

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/geovanib1973/ai_application.git
    cd ai_application
    ```

2.  **Create and activate a virtual environment (recommended)**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install the dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: If a `requirements.txt` file is not yet available, you can manually install the core dependencies with:*
    ```bash
    pip install cx_Oracle chromadb llama-cpp-python pydub jiwer datasets soundfile psutil pandas numpy
    ```

4.  **Configure environment variables**: For proper operation, adjust the paths and database (Oracle) credentials in the corresponding scripts.
    *   **For `aud_text`**: Modify `RUTA_BASE`, `RUTA_MODELOS_VOSK`, `RUTA_MODELOS_WHISPER`, and the Oracle credentials.
    *   **For `standar_descriptions`**: Modify `PROJECT_ROOT`, `DB_USER`, `DB_PASS`, and `DB_DSN`.

## Basic Usage

### Audio Transcription
To start the worker that processes transcription tasks, run:
```bash
python aud_text/worker_audio_texto.py
```

### Description Standardization
To vectorize new descriptions and assign families, run the scripts in order:
1.  `python standar_descriptions/embeddings_externas_bge.py`
2.  `python standar_descriptions/embeddings_internas_bge.py`
3.  `python standar_descriptions/asignar_familias_bge.py`

## Evaluation and Experiments

To reproduce the experiments and obtain performance metrics:

1.  **Audio module evaluation**:
    ```bash
    python to_test_aud_text/benchmark_large.py
    python to_test_aud_text/eval_commonvoice.py
    ```

2.  **Standardization module evaluation**:
    ```bash
    python to_test_standDesc/evaluate_semantic_pipeline.py
    ```

## License
This project is licensed under the MIT License. See the `LICENSE` file for more details.

## How to Cite This Work
If you use this code in your research, please cite the repository as:

> geovanib1973 (2026). *ai_application: Python code snippets for audio transcription and description standardization (Version 1.0.0)*. [Source code]. Available at: https://github.com/geovanib1973/ai_application.

## Contributing
Contributions, bug reports, and suggestions are welcome. Please open an issue or a pull request in the repository.
