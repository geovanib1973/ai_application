import os
import time
import json
import wave
import subprocess
import threading
import smtplib
from email.message import EmailMessage
from pathlib import Path
import cx_Oracle

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
RUTA_BASE = r"X:\proyecto_ai_ANDARES"
CARPETA_ENTRADA = os.path.join(RUTA_BASE, "tex_audio", "entrada")
CARPETA_FRAGMENTOS = os.path.join(RUTA_BASE, "tex_audio", "fragmentos")
CARPETA_TRANS = os.path.join(RUTA_BASE, "tex_audio", "transcripciones")
os.makedirs(CARPETA_ENTRADA, exist_ok=True)
os.makedirs(CARPETA_FRAGMENTOS, exist_ok=True)
os.makedirs(CARPETA_TRANS, exist_ok=True)

RUTA_MODELOS_VOSK = r"X:\proyecto_ai_ANDARES\tex_audio\mod_vosk\vosk-model-es-0.42"
RUTA_MODELOS_WHISPER = r"X:\proyecto_ai_ANDARES\tex_audio\models"

SMTP_SERVER = "MAIL_IP"
SMTP_PORT = MAIL_PORT
SMTP_USER = "user_ia@andares.edu"
SMTP_PASS = "Mail_Pass"

dsn = cx_Oracle.makedsn("DB_IP", DB_PORT, service_name="SERVICE_NAME")
def get_connection():
    return cx_Oracle.connect(user="DB_USER", password="DB_PASS", dsn=dsn)    

def obtener_duracion_segundos(ruta_audio):
    cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
           '-of', 'default=noprint_wrappers=1:nokey=1', ruta_audio]
    result = subprocess.run(cmd, capture_output=True, text=True, shell=True)
    if result.returncode != 0:
        raise Exception(f"Error al obtener duración: {result.stderr}")
    return float(result.stdout.strip())

def dividir_audio_ffmpeg(ruta_audio, intervalo_seg=900):
    duracion_total = obtener_duracion_segundos(ruta_audio)
    fragmentos = []
    nombre_base = Path(ruta_audio).stem
    for i, start in enumerate(range(0, int(duracion_total), intervalo_seg)):
        end = min(start + intervalo_seg, duracion_total)
        ruta_frag = os.path.join(CARPETA_FRAGMENTOS, f"{nombre_base}_part_{i+1}.wav")
        cmd = ['ffmpeg', '-i', ruta_audio, '-ss', str(start), '-to', str(end),
               '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', '-y', ruta_frag]
        subprocess.run(cmd, check=True, capture_output=True, shell=True)
        fragmentos.append(ruta_frag)
    return fragmentos

def transcribir_vosk(ruta_wav):
    from vosk import Model, KaldiRecognizer
    if not os.path.exists(RUTA_MODELOS_VOSK):
        raise Exception(f"Modelo Vosk no encontrado en {RUTA_MODELOS_VOSK}")
    model = Model(RUTA_MODELOS_VOSK)
    wf = wave.open(ruta_wav, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)
    texto = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            if "text" in res:
                texto.append(res["text"])
    res_final = json.loads(rec.FinalResult())
    if "text" in res_final:
        texto.append(res_final["text"])
    wf.close()
    return " ".join(texto)

def transcribir_whisper(ruta_audio, modelo_nombre):
    import whisper_parallel_cpu
    texto = whisper_parallel_cpu.transcribe(ruta_audio, model=modelo_nombre)
    return texto

def enviar_correo(destino, nombre_usuario, asunto, cuerpo):
    msg = EmailMessage()
    msg["Subject"] = asunto
    msg["From"] = SMTP_USER
    msg["To"] = destino
    msg.set_content(cuerpo)
    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
        server.login(SMTP_USER, SMTP_PASS)
        server.send_message(msg)

def procesar_tarea(id_trans):
    print(f"🔄 Procesando tarea {id_trans}...")
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT TA.RUTA_AUDIO, TA.ID_AMOD, TA.DIVIDIR, TA.ES_EXTERNO,
               U.CORREO_CORP, U.NOMBRE || ' ' || U.PRIM_APELLIDO AS NOMBRE_USUARIO,
               AM.DESCRIPCIONT_AMO, TM.ID_TMOD, TA.FRAGMENTO_ACTUAL, TA.TOTAL_FRAGMENTOS
        FROM TRANS_AUDIO TA
        JOIN IA_USER_SIS_ALMEST U ON TA.ID_US_S_ALM = U.ID_US_S_ALM
        JOIN ARCHIV_MODELO AM ON TA.ID_AMOD = AM.ID_AMOD
        JOIN TECNO_MODELO TM ON AM.ID_TMOD = TM.ID_TMOD
        WHERE TA.ID_TRANS = :id_trans
    """, id_trans=id_trans)
    row = cur.fetchone()
    if not row:
        print(f"⚠️ Tarea {id_trans} no encontrada.")
        cur.close()
        conn.close()
        return
    (ruta_audio, id_amod, dividir, es_externo,
     correo, nombre_usuario, desc_modelo, id_tmod,
     frag_actual, total_frag) = row

    es_vosk = (id_tmod == 1)
    modelo_whisper = desc_modelo if not es_vosk else None

    duracion_seg = obtener_duracion_segundos(ruta_audio)
    dividir_real = dividir and (duracion_seg >= 900)

    cur.execute("UPDATE TRANS_AUDIO SET ESTADO = 'PROCESANDO', FECHA_INICIO = SYSDATE WHERE ID_TRANS = :id_trans", id_trans=id_trans)
    conn.commit()

    texto_completo = ""
    error = None
    temp_wav = None
    fragmentos = []
    try:
        if dividir_real:
            if total_frag == 0:
                fragmentos = dividir_audio_ffmpeg(ruta_audio, 900)
                total = len(fragmentos)
                cur.execute("UPDATE TRANS_AUDIO SET TOTAL_FRAGMENTOS = :tot, FRAGMENTO_ACTUAL = 0 WHERE ID_TRANS = :id_trans",
                            tot=total, id_trans=id_trans)
                conn.commit()
            else:
                for i in range(1, total_frag+1):
                    frag_path = os.path.join(CARPETA_FRAGMENTOS, f"{Path(ruta_audio).stem}_part_{i}.wav")
                    if os.path.exists(frag_path):
                        fragmentos.append(frag_path)
                    else:
                        fragmentos = dividir_audio_ffmpeg(ruta_audio, 900)
                        break

            for idx in range(frag_actual, len(fragmentos)):
                frag = fragmentos[idx]
                if es_vosk:
                    texto_parcial = transcribir_vosk(frag)
                else:
                    texto_parcial = transcribir_whisper(frag, modelo_whisper)
                texto_completo += f"\n--- Fragmento {idx+1} ---\n{texto_parcial}\n"
                asunto_frag = f"Transcripción parcial de {Path(ruta_audio).name} - Fragmento {idx+1}/{len(fragmentos)}"
                cuerpo_frag = f"Hola {nombre_usuario},\n\nSe ha completado la transcripción del fragmento {idx+1} de {len(fragmentos)} de tu audio '{Path(ruta_audio).name}'.\n\nTexto del fragmento:\n\n{texto_parcial}\n\nEl proceso continúa."
                enviar_correo(correo, nombre_usuario, asunto_frag, cuerpo_frag)
                cur.execute("UPDATE TRANS_AUDIO SET FRAGMENTO_ACTUAL = :idx WHERE ID_TRANS = :id_trans",
                            idx=idx+1, id_trans=id_trans)
                conn.commit()
            asunto_final = f"Transcripción completa de {Path(ruta_audio).name}"
            cuerpo_final = f"Hola {nombre_usuario},\n\nLa transcripción completa de tu audio '{Path(ruta_audio).name}' ha finalizado.\n\nTexto completo:\n\n{texto_completo}"
            enviar_correo(correo, nombre_usuario, asunto_final, cuerpo_final)
        else:
            if es_vosk:
                if not ruta_audio.lower().endswith('.wav'):
                    temp_wav = os.path.join(CARPETA_FRAGMENTOS, f"temp_{id_trans}.wav")
                    subprocess.run(['ffmpeg', '-i', ruta_audio, '-acodec', 'pcm_s16le',
                                    '-ar', '16000', '-ac', '1', '-y', temp_wav],
                                   check=True, capture_output=True, shell=True)
                    ruta_procesar = temp_wav
                else:
                    ruta_procesar = ruta_audio
                texto_completo = transcribir_vosk(ruta_procesar)
            else:
                texto_completo = transcribir_whisper(ruta_audio, modelo_whisper)
            asunto = f"Transcripción completada: {Path(ruta_audio).name}"
            cuerpo = f"Hola {nombre_usuario},\n\nTu audio '{Path(ruta_audio).name}' ha sido transcrito.\n\nTexto completo:\n\n{texto_completo}"
            enviar_correo(correo, nombre_usuario, asunto, cuerpo)

        # Guardar archivo de texto
        nombre_base = Path(ruta_audio).stem
        ruta_txt = os.path.join(CARPETA_TRANS, f"{nombre_base}_transcripcion.txt")
        with open(ruta_txt, "w", encoding="utf-8") as f:
            f.write(texto_completo)

        cur.execute("""
            UPDATE TRANS_AUDIO 
            SET ESTADO = 'COMPLETADO', TEXTO_FINAL = :texto, FECHA_FIN = SYSDATE, CORREO_ENVIADO = 1 
            WHERE ID_TRANS = :id_trans
        """, texto=texto_completo, id_trans=id_trans)
        conn.commit()

        # Limpieza de archivos
        try:
            if os.path.exists(ruta_audio):
                os.remove(ruta_audio)
                print(f"   Audio eliminado: {ruta_audio}")
        except Exception as e:
            print(f"   Error al borrar audio: {e}")
        try:
            if os.path.exists(ruta_txt):
                os.remove(ruta_txt)
                print(f"   Transcripción eliminada: {ruta_txt}")
        except Exception as e:
            print(f"   Error al borrar transcripción: {e}")
        if dividir_real:
            for frag in fragmentos:
                try:
                    if os.path.exists(frag):
                        os.remove(frag)
                except Exception as e:
                    print(f"   Error al borrar fragmento {frag}: {e}")
        if temp_wav and os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
                print(f"   Temporal eliminado: {temp_wav}")
            except Exception as e:
                print(f"   Error al borrar temporal: {e}")

        print(f"✅ Tarea {id_trans} completada exitosamente.")
    except Exception as e:
        error = str(e)
        cur.execute("UPDATE TRANS_AUDIO SET ESTADO = 'ERROR', MENSAJE_ERROR = :err WHERE ID_TRANS = :id_trans",
                    err=error, id_trans=id_trans)
        conn.commit()
        print(f"❌ Error en tarea {id_trans}: {error}")
    finally:
        cur.close()
        conn.close()

def worker_loop(intervalo_segundos=10):
    print("🚀 Worker de audio a texto iniciado. Esperando tareas...")
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE TRANS_AUDIO SET ESTADO = 'PENDIENTE' WHERE ESTADO = 'PROCESANDO'")
    conn.commit()
    cur.close()
    conn.close()
    print("✅ Tareas en PROCESANDO reiniciadas a PENDIENTE.")
    while True:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT ID_TRANS FROM (
                SELECT ID_TRANS FROM TRANS_AUDIO 
                WHERE ESTADO = 'PENDIENTE'               
                ORDER BY FECHA_INICIO
            ) WHERE ROWNUM = 1
        """)
        row = cur.fetchone()
        cur.close()
        conn.close()
        if row:
            procesar_tarea(row[0])
        else:
            time.sleep(intervalo_segundos)

def iniciar_worker():
    hilo = threading.Thread(target=worker_loop, daemon=True, name="WorkerAudioTexto")
    hilo.start()
    print("Worker de audio a texto iniciado en segundo plano.")
    return hilo

if __name__ == '__main__':
    worker_loop()
