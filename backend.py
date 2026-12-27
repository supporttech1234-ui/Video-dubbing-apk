from concurrent.futures import ThreadPoolExecutor
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import json
import os
import uuid
import subprocess
import shutil
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
GROQ_API_KEY = ""
env_path = os.path.join(BASE_DIR, ".env")
if os.path.exists(env_path):
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("GROQ_API_KEY="):
                GROQ_API_KEY = line.split("=", 1)[1].strip()
                break
if not GROQ_API_KEY:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

if GROQ_API_KEY:
    print("GROQ_API_KEY: configured")
else:
    print("GROQ_API_KEY: not configured (local Whisper mode)")
WHISPER_BIN = os.path.join(BASE_DIR, "whisper.cpp/build/bin/whisper-cli")
WHISPER_MODEL = os.path.join(BASE_DIR, "whisper.cpp/models/ggml-large-v3.bin")

WHISPER_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin"

def ensure_whisper_model():
    if os.path.exists(WHISPER_MODEL) and os.path.getsize(WHISPER_MODEL) > 1000000000:
        print("WHISPER MODEL: already available", flush=True)
        return

    os.makedirs(os.path.dirname(WHISPER_MODEL), exist_ok=True)
    print("WHISPER MODEL: downloading medium model...", flush=True)

    import urllib.request
    urllib.request.urlretrieve(WHISPER_MODEL_URL, WHISPER_MODEL)

    print("WHISPER MODEL: download complete", flush=True)

os.makedirs(UPLOAD_DIR, exist_ok=True)


def cleanup_old_uploads():
    cutoff = time.time() - (48 * 60 * 60)

    for entry in os.scandir(UPLOAD_DIR):
        try:
            if entry.is_file(follow_symlinks=False):
                if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                    os.remove(entry.path)
                    print(f"OLD UPLOAD DELETED: {entry.name}", flush=True)
        except OSError as exc:
            print(f"CLEANUP WARNING: {exc}", flush=True)



if not GROQ_API_KEY:
    ensure_whisper_model()




def transcribe_with_groq_chunked(audio_path):
    import subprocess
    import tempfile
    import math
    from concurrent.futures import ThreadPoolExecutor

    CHUNK_SECONDS = 60
    MAX_WORKERS = 2

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path
        ],
        capture_output=True,
        text=True,
        check=True
    )

    total_duration = float(probe.stdout.strip())
    chunk_count = math.ceil(total_duration / CHUNK_SECONDS)

    print(
        f"GROQ PARALLEL TRANSCRIPTION: {total_duration:.2f}s, "
        f"chunks={chunk_count}, workers={MAX_WORKERS}",
        flush=True
    )

    all_segments = []
    all_text = []

    class ChunkedTranscription:
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        jobs = []

        for i in range(chunk_count):
            start_time = i * CHUNK_SECONDS
            duration = min(CHUNK_SECONDS, total_duration - start_time)
            chunk_path = os.path.join(tmpdir, f"chunk_{i:03d}.wav")

            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", str(start_time),
                    "-i", audio_path,
                    "-t", str(duration),
                    "-ac", "1",
                    "-ar", "16000",
                    "-c:a", "pcm_s16le",
                    chunk_path
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True
            )

            jobs.append((i, start_time, chunk_path))

        def transcribe_job(job):
            i, start_time, chunk_path = job
            print(f"GROQ CHUNK {i + 1}/{chunk_count} START", flush=True)
            result = transcribe_with_groq(chunk_path)
            print(f"GROQ CHUNK {i + 1}/{chunk_count} COMPLETE", flush=True)
            return i, start_time, result

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(transcribe_job, job) for job in jobs]

            for future in futures:
                i, start_time, result = future.result()

                chunk_text = getattr(result, "text", "") or ""
                if chunk_text.strip():
                    all_text.append(chunk_text.strip())

                for seg in (getattr(result, "segments", None) or []):
                    if isinstance(seg, dict):
                        seg_start = float(seg.get("start", 0.0) or 0.0)
                        seg_end = float(seg.get("end", seg_start) or seg_start)
                        seg_text = seg.get("text", "") or ""
                    else:
                        seg_start = float(getattr(seg, "start", 0.0) or 0.0)
                        seg_end = float(getattr(seg, "end", seg_start) or seg_start)
                        seg_text = getattr(seg, "text", "") or ""

                    all_segments.append({
                        "id": len(all_segments),
                        "start": round(seg_start + start_time, 3),
                        "end": round(seg_end + start_time, 3),
                        "text": str(seg_text).strip()
                    })

    merged = ChunkedTranscription()
    merged.text = " ".join(all_text).strip()
    merged.segments = all_segments

    print(
        f"GROQ PARALLEL TRANSCRIPTION COMPLETE: {len(all_segments)} segments",
        flush=True
    )

    return merged


def transcribe_with_groq(audio_path):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured")

    from groq import Groq

    client = Groq(
        api_key=GROQ_API_KEY,
        timeout=180.0
    )

    print(
        f"GROQ TRANSCRIPTION START: {os.path.basename(audio_path)} "
        f"({os.path.getsize(audio_path)} bytes)",
        flush=True
    )

    with open(audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3",
            language="ta",
            prompt="இந்த வீடியோவில் பேசப்படுவது இயல்பான தமிழ் உரையாடல். தமிழில் தெளிவாகவும் சரியான தமிழ் வார்த்தைகளாகவும் எழுதவும்.",
            response_format="verbose_json",
            timestamp_granularities=["segment"]
        )

    print("GROQ TRANSCRIPTION COMPLETE", flush=True)

    return transcription


def clean_transcript(text):
    """
    Light cleanup for Whisper output before translation.
    Removes obvious immediate repeated words/phrases and normalizes spacing.
    Supports Tamil and English Unicode text.
    """
    import re

    text = str(text or "").strip()
    if not text:
        return ""

    # Normalize whitespace.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()

    # Remove immediately repeated identical words using Unicode-safe token logic.
    words = text.split()
    cleaned_words = []

    for word in words:
        if cleaned_words and word.casefold() == cleaned_words[-1].casefold():
            continue
        cleaned_words.append(word)

    text = " ".join(cleaned_words)

    # Remove immediately repeated complete sentences/phrases.
    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    cleaned_sentences = []

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if (
            cleaned_sentences
            and sentence.casefold() == cleaned_sentences[-1].casefold()
        ):
            continue

        cleaned_sentences.append(sentence)

    return " ".join(cleaned_sentences)


def split_dialogue_segments(text, max_chars=500):
    """
    Split a movie transcript into reasonably sized dialogue segments.
    Keeps punctuation-based boundaries and avoids creating huge translation chunks.
    """
    text = str(text or "").strip()
    if not text:
        return []

    import re

    # Normalize obvious Whisper spacing/repetition issues.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()

    # First split on line breaks and common sentence-ending punctuation.
    parts = re.split(r"(?<=[.!?。！？])\s+|\n+", text)

    segments = []
    current = ""

    for part in parts:
        part = part.strip()
        if not part:
            continue

        if not current:
            current = part
        elif len(current) + 1 + len(part) <= max_chars:
            current += " " + part
        else:
            segments.append(current.strip())
            current = part

    if current:
        segments.append(current.strip())

    return segments



def detect_dialogue_roles(text):
    """
    Use the LLM to classify each movie dialogue segment as:
    Hero, Heroine, Villain, or Other.

    Returns a list of dictionaries:
    [{"text": "...", "role": "Hero"}, ...]
    """
    segments = split_dialogue_segments(text)

    if not segments:
        return []

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured")

    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY)

    numbered = "\n".join(
        f"{i + 1}. {segment}"
        for i, segment in enumerate(segments)
    )

    prompt = f"""
Classify the speaker role of each movie dialogue line.

Possible roles:
- Hero
- Heroine
- Villain
- Other

Use the dialogue context and wording to make the best inference.
Do not change any dialogue.
Do not add explanations.

Return ONLY valid JSON in this exact structure:
[
  {{"index": 1, "role": "Hero"}},
  {{"index": 2, "role": "Other"}}
]

DIALOGUES:
{numbered}
"""

    response = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a movie dialogue character classifier. "
                    "Classify each line into exactly one of: "
                    "Hero, Heroine, Villain, Other."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=1024,
        include_reasoning=False
    )

    raw = response.choices[0].message.content.strip()

    try:
        classifications = json.loads(raw)
    except Exception as e:
        raise RuntimeError(
            "Character role classification returned invalid JSON: "
            + str(e)
        )

    role_map = {
        "hero": "Hero",
        "heroine": "Heroine",
        "villain": "Villain",
        "other": "Other"
    }

    result = []

    for i, segment in enumerate(segments):
        assigned = "Other"

        for item in classifications:
            if int(item.get("index", -1)) == i + 1:
                assigned = role_map.get(
                    str(item.get("role", "Other")).strip().lower(),
                    "Other"
                )
                break

        result.append({
            "text": segment,
            "role": assigned
        })

    print(
        f"MULTI VOICE: classified {len(result)} dialogue segments",
        flush=True
    )

    return result



def detect_timestamped_dialogue_roles(segments):
    """Classify the exact timestamped subtitle segments by role."""
    if not segments:
        return ["Other"] * len(segments)

    if not GROQ_API_KEY:
        print("MULTI VOICE: GROQ key missing; using Other", flush=True)
        return ["Other"] * len(segments)

    from groq import Groq

    numbered = "\n".join(
        f"{i + 1}. {str(seg.get('text', '')).strip()}"
        for i, seg in enumerate(segments)
    )

    prompt = f"""
Classify each numbered movie dialogue line as Hero, Heroine, Villain, or Other.
Use context only when reasonably clear. If uncertain, choose Other.
Return ONLY valid JSON:
[{{"index": 1, "role": "Hero"}}]

DIALOGUES:
{numbered}
"""

    try:
        client = Groq(api_key=GROQ_API_KEY)
        response = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[
                {
                    "role": "system",
                    "content": "Classify dialogue roles. Return only the requested JSON."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_completion_tokens=2048,
            include_reasoning=False
        )

        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        classifications = json.loads(raw)
        role_map = {
            "hero": "Hero",
            "heroine": "Heroine",
            "villain": "Villain",
            "other": "Other"
        }
        result = ["Other"] * len(segments)

        for item in classifications:
            index = int(item.get("index", 0)) - 1
            role = role_map.get(
                str(item.get("role", "Other")).strip().lower(),
                "Other"
            )
            if 0 <= index < len(result):
                result[index] = role

        print(
            f"MULTI VOICE: classified {len(result)} timestamped segments",
            flush=True
        )
        return result

    except Exception as e:
        print(
            f"MULTI VOICE: classification failed; using Other: {e}",
            flush=True
        )
        return ["Other"] * len(segments)


def translate_movie_dialogue(text, src_lang="tam_Taml", tgt_lang="eng_Latn", role="Other"):
    """
    Translate movie dialogue segments using Groq.
    Keeps the existing segment-based TTS pipeline unchanged.
    """
    segments = split_dialogue_segments(text)

    if not segments:
        return ""

    translated_segments = []

    for i, current in enumerate(segments):
        translated = translate_text(
            current,
            src_lang=src_lang,
            tgt_lang=tgt_lang
        )

        if not translated:
            raise RuntimeError(
                f"Empty Groq translation returned for segment {i + 1}"
            )

        translated_segments.append(translated)
        print(
            f"GROQ TRANSLATION: segment {i + 1}/{len(segments)}",
            flush=True
        )

    return "\n".join(translated_segments)

def log_memory(label):
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports ru_maxrss in KB
        print(
            f"MEMORY {label}: {usage / 1024:.1f} MB",
            flush=True
        )
    except Exception as e:
        print(
            "MEMORY LOG ERROR:",
            repr(e),
            flush=True
        )



def translate_text(text, src_lang="tam_Taml", tgt_lang="eng_Latn"):
    if not text or not text.strip():
        return ""

    lang_map = {
        "eng_Latn": "English",
        "spa_Latn": "Spanish",
        "tam_Taml": "Tamil",
        "hin_Deva": "Hindi",
        "zho_Hans": "Chinese (Simplified)",
        "fra_Latn": "French",
        "por_Latn": "Portuguese",
        "deu_Latn": "German",
        "jpn_Jpan": "Japanese",
        "kor_Hang": "Korean",
    }

    if src_lang not in lang_map or tgt_lang not in lang_map:
        raise RuntimeError(
            f"Unsupported translation direction: {src_lang} -> {tgt_lang}"
        )

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured")

    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY)

    response = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional movie dialogue translator. "
                    "Translate naturally and accurately. Preserve the meaning, "
                    "emotion, names and dialogue style. Return only the translation. "
                    "Do not explain or add notes."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Translate from {lang_map[src_lang]} "
                    f"to {lang_map[tgt_lang]}.\n"
                    "Keep the original meaning and natural spoken dialogue style.\n\n"
                    f"TEXT:\n{text}"
                )
            }
        ],
        temperature=0.2,
        max_completion_tokens=900,
        include_reasoning=False
    )

    translated = response.choices[0].message.content.strip()

    if not translated:
        raise RuntimeError("Groq translation returned empty result")

    print("GROQ TRANSLATION:", translated, flush=True)
    return translated


def merge_video_audio(video_path, audio_path, output_path):
    duration_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]

    duration_result = subprocess.run(
        duration_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )

    if duration_result.returncode != 0:
        raise RuntimeError("Could not determine video duration")

    video_duration = float(duration_result.stdout.strip())

    audio_check_cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        video_path
    ]

    audio_check = subprocess.run(
        audio_check_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )

    if audio_check.returncode != 0:
        raise RuntimeError("Could not inspect original video audio")

    has_original_audio = bool(audio_check.stdout.strip())

    print(
        f"FFMPEG: original video duration = {video_duration:.2f}s",
        flush=True
    )
    print(
        f"FFMPEG: original audio present = {has_original_audio}",
        flush=True
    )

    cmd = ["ffmpeg", "-y", "-i", video_path, "-i", audio_path]

    if has_original_audio:
        cmd += [
            "-filter_complex",
            "[0:a]volume=0.10[orig];"
            "[1:a]volume=2.0[dub];"
            "[orig][dub]amix=inputs=2:duration=longest:dropout_transition=0[out]",
            "-map", "0:v:0",
            "-map", "[out]"
        ]
    else:
        cmd += [
            "-map", "0:v:0",
            "-map", "1:a:0"
        ]

    cmd += [
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-t", f"{video_duration:.3f}",
        output_path
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )

    print("FFMPEG MERGE OUTPUT:", flush=True)
    print(result.stdout, flush=True)

    if result.returncode != 0:
        raise RuntimeError("Video/audio merge failed")

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("Merged video was not created")

    return output_path

def get_multivoice_voice(role, direction):
    """
    Select a different TTS voice for each detected movie character.
    Supports all 10 target languages.
    """
    role = str(role or "Other").strip().lower()
    direction = str(direction or "ta-en").strip().lower()

    # Voice is selected by the DUBBED/target language.
    lang = direction.split("-")[-1]

    voices = {
        "en": {
            "hero": "en-US-AndrewNeural",
            "heroine": "en-US-AvaNeural",
            "villain": "en-US-ChristopherNeural",
            "other": "en-US-BrianNeural",
        },
        "es": {
            "hero": "es-ES-AlvaroNeural",
            "heroine": "es-ES-ElviraNeural",
            "villain": "es-MX-JorgeNeural",
            "other": "es-MX-DaliaNeural",
        },
        "ta": {
            "hero": "ta-IN-ValluvarNeural",
            "heroine": "ta-IN-PallaviNeural",
            "villain": "ta-LK-KumarNeural",
            "other": "ta-LK-SaranyaNeural",
        },
        "hi": {
            "hero": "hi-IN-MadhurNeural",
            "heroine": "hi-IN-SwaraNeural",
            "villain": "hi-IN-MadhurNeural",
            "other": "hi-IN-SwaraNeural",
        },
        "zh": {
            "hero": "zh-CN-YunjianNeural",
            "heroine": "zh-CN-XiaoxiaoNeural",
            "villain": "zh-CN-YunyangNeural",
            "other": "zh-CN-XiaoyiNeural",
        },
        "fr": {
            "hero": "fr-FR-HenriNeural",
            "heroine": "fr-FR-EloiseNeural",
            "villain": "fr-FR-RemyMultilingualNeural",
            "other": "fr-FR-DeniseNeural",
        },
        "pt": {
            "hero": "pt-BR-AntonioNeural",
            "heroine": "pt-BR-FranciscaNeural",
            "villain": "pt-PT-DuarteNeural",
            "other": "pt-PT-RaquelNeural",
        },
        "de": {
            "hero": "de-DE-ChristophNeural",
            "heroine": "de-DE-TanjaNeural",
            "villain": "de-CH-JanNeural",
            "other": "de-AT-IngridNeural",
        },
        "ja": {
            "hero": "ja-JP-KeitaNeural",
            "heroine": "ja-JP-NanamiNeural",
            "villain": "ja-JP-KeitaNeural",
            "other": "ja-JP-NanamiNeural",
        },
        "ko": {
            "hero": "ko-KR-InJoonNeural",
            "heroine": "ko-KR-SunHiNeural",
            "villain": "ko-KR-HyunsuMultilingualNeural",
            "other": "ko-KR-SunHiNeural",
        },
    }

    selected = voices.get(lang, voices["en"])
    return selected.get(role, selected["other"])


def synthesize_tts(text, output_path, voice="en-US-JennyNeural"):
    import time

    if not text.strip():
        raise RuntimeError("TTS text is empty")

    cmd = [
        "edge-tts",
        "--voice", voice,
        "--text", text,
        "--write-media", output_path,
    ]

    delays = [5, 10, 20, 30, 45]
    last_error = "Unknown TTS error"

    for attempt in range(len(delays) + 1):
        try:
            if os.path.exists(output_path):
                os.remove(output_path)

            print(
                f"TTS ATTEMPT {attempt + 1}/{len(delays) + 1}: {voice}",
                flush=True
            )

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180
            )

            print("TTS ENGINE OUTPUT:", flush=True)
            print(result.stdout, flush=True)

            if (
                result.returncode == 0
                and os.path.exists(output_path)
                and os.path.getsize(output_path) > 0
            ):
                print("TTS SUCCESS", flush=True)
                return output_path

            last_error = result.stdout or "TTS output missing or empty"

        except Exception as e:
            last_error = str(e)

        if os.path.exists(output_path):
            os.remove(output_path)

        print(
            f"TTS RETRY {attempt + 1}/{len(delays) + 1} FAILED: {last_error}",
            flush=True
        )

        if attempt < len(delays):
            time.sleep(delays[attempt])

    raise RuntimeError(
        f"TTS failed after {len(delays) + 1} attempts: {last_error}"
    )

def translate_timestamped_segments_batch(
    segments,
    src_lang="tam_Taml",
    tgt_lang="eng_Latn",
    role="Other"
):
    """Translate timestamped dialogue segments using Groq."""
    if not segments:
        raise RuntimeError("No segments available for translation")

    items = []

    for i, seg in enumerate(segments):
        text = str(seg.get("text", "")).strip()

        if not text or not any(ch.isalnum() for ch in text):
            continue

        items.append({
            "index": i,
            "text": text
        })

    if not items:
        raise RuntimeError("No usable dialogue segments for translation")

    print(
        f"GROQ BATCH TRANSLATION START: {len(items)} segments",
        flush=True
    )

    translated_segments = []

    for item in items:
        log_memory(f"GROQ BEFORE SEGMENT {item['index'] + 1}")

        translated = translate_text(
            item["text"],
            src_lang=src_lang,
            tgt_lang=tgt_lang
        )

        log_memory(f"GROQ AFTER SEGMENT {item['index'] + 1}")

        if not translated:
            raise RuntimeError(
                f"Empty Groq translation for segment {item['index'] + 1}"
            )

        translated_segments.append({
            "id": item["index"],
            "start": float(
                segments[item["index"]].get("start", 0)
            ),
            "end": float(
                segments[item["index"]].get(
                    "end",
                    segments[item["index"]].get("start", 0)
                )
            ),
            "text": item["text"],
            "translated_text": translated
        })

        print(
            f"GROQ TRANSLATION: segment "
            f"{item['index'] + 1}/{len(items)}",
            flush=True
        )

    if len(translated_segments) != len(items):
        raise RuntimeError(
            "Groq translation count mismatch"
        )

    print(
        f"GROQ BATCH TRANSLATION OK: "
        f"{len(translated_segments)} segments",
        flush=True
    )

    return translated_segments


def build_timestamped_dubbed_audio(
    segments,
    src_lang,
    tgt_lang,
    voice,
    voice_mode="one",
    direction="ta-en"
):
    """
    Translate timestamped segments, generate TTS, fit each TTS
    clip to its original dialogue duration, then mix at the
    original start times.
    """

    if not segments:
        raise RuntimeError("No timestamped segments available")

    work_dir = os.path.join(
        UPLOAD_DIR,
        "dub_" + uuid.uuid4().hex
    )
    os.makedirs(work_dir, exist_ok=True)

    segment_files = []
    translated_segments = []

    try:
        total = len(segments)

        segment_roles = (
            detect_timestamped_dialogue_roles(segments)
            if voice_mode == "multi"
            else ["Other"] * total
        )

        # Translate all SRT dialogue segments in ONE Groq request.
        translated_segments = translate_timestamped_segments_batch(
            segments,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            role="Other"
        )

        translation_by_index = {
            item["id"]: item["translated_text"]
            for item in translated_segments
        }

        translated_segments = []
        tts_jobs = []

        # Prepare all valid subtitle jobs first.
        for i, seg in enumerate(segments):
            text = str(seg.get("text", "")).strip()

            if not text or not any(ch.isalnum() for ch in text):
                print(f"DUB SKIP NON-SPEECH SEGMENT {i + 1}: {text!r}", flush=True)
                continue

            start_time = float(seg.get("start", 0))
            end_time = float(seg.get("end", start_time))

            if end_time <= start_time:
                end_time = start_time + 0.5

            target_duration = max(0.5, end_time - start_time)
            segment_id = int(seg.get("id", i))
            translated = translation_by_index.get(segment_id, "").strip()

            if not translated:
                print(f"DUB WARNING: empty translation for segment {i + 1}", flush=True)
                continue

            segment_role = (
                segment_roles[i] if i < len(segment_roles) else "Other"
            )
            segment_voice = (
                get_multivoice_voice(segment_role, direction)
                if voice_mode == "multi"
                else voice
            )

            raw_path = os.path.join(
                work_dir, f"raw_{i}_{uuid.uuid4().hex}.mp3"
            )
            fitted_path = os.path.join(
                work_dir, f"segment_{i}_{uuid.uuid4().hex}.mp3"
            )

            translated_segments.append({
                "id": segment_id,
                "start": start_time,
                "end": end_time,
                "text": text,
                "translated_text": translated
            })

            tts_jobs.append({
                "index": i,
                "start": start_time,
                "target_duration": target_duration,
                "translated": translated,
                "voice": segment_voice,
                "raw_path": raw_path,
                "fitted_path": fitted_path
            })

        # Generate TTS clips sequentially to reduce HTTP 503 errors.
        for job in tts_jobs:
            synthesize_tts(
                job["translated"],
                job["raw_path"],
                voice=job["voice"]
            )

            # Fit clips in subtitle order to preserve SRT timing.

            raw_path = job["raw_path"]
            fitted_path = job["fitted_path"]
            target_duration = job["target_duration"]
            start_time = job["start"]

            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    raw_path
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            if probe.returncode != 0:
                raise RuntimeError("Could not determine TTS duration")

            raw_duration = float(probe.stdout.strip())
            tempo = max(0.50, min(4.0, raw_duration / target_duration))

            tempo_result = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", raw_path,
                    "-filter:a", f"atempo={tempo:.6f}",
                    "-c:a", "libmp3lame", "-b:a", "192k",
                    fitted_path
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            if tempo_result.returncode != 0:
                raise RuntimeError(
                    "TTS timing adjustment failed: "
                    + tempo_result.stdout[-3000:]
                )

            fitted_probe = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    fitted_path
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            if fitted_probe.returncode != 0:
                raise RuntimeError("Could not determine fitted TTS duration")

            fitted_duration = float(fitted_probe.stdout.strip())

            if fitted_duration > target_duration:
                trim_path = fitted_path + ".trim.mp3"
                trim_result = subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", fitted_path,
                        "-t", f"{target_duration:.3f}",
                        "-c:a", "libmp3lame", "-b:a", "192k",
                        trim_path
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True
                )

                if trim_result.returncode != 0:
                    raise RuntimeError(
                        "TTS exact-duration trim failed: "
                        + trim_result.stdout[-3000:]
                    )

                os.replace(trim_path, fitted_path)
                fitted_duration = target_duration

            print(
                f"DUB TTS FITTED: tempo={tempo:.3f}, "
                f"duration={fitted_duration:.3f}s",
                flush=True
                )

            segment_files.append((start_time, fitted_path))

        if not segment_files:
            raise RuntimeError(
                "No segment TTS audio was generated"
            )

        inputs = []
        filters = []

        for i, (start, path) in enumerate(segment_files):
            inputs.extend([
                "-i",
                path
            ])

            delay_ms = max(
                0,
                int(round(start * 1000))
            )

            filters.append(
                f"[{i}:a]"
                f"adelay={delay_ms}:all=1"
                f"[a{i}]"
            )

        labels = "".join(
            f"[a{i}]"
            for i in range(len(segment_files))
        )

        filters.append(
            f"{labels}"
            f"amix=inputs={len(segment_files)}:"
            f"duration=longest:"
            f"dropout_transition=0"
            f"[out]"
        )

        output_name = (
            "timestamped_tts_" +
            uuid.uuid4().hex +
            ".mp3"
        )

        output_path = os.path.join(
            UPLOAD_DIR,
            output_name
        )

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            output_path
        ]

        result = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Timestamp audio mix failed: "
                + result.stdout[-3000:]
            )

        if (
            not os.path.exists(output_path)
            or os.path.getsize(output_path) == 0
        ):
            raise RuntimeError(
                "Timestamped TTS output was not created"
            )

        print(
            f"DUB MIX OK: {output_name}",
            flush=True
        )

        return (
            output_name,
            translated_segments
        )

    finally:
        shutil.rmtree(
            work_dir,
            ignore_errors=True
        )

class Handler(BaseHTTPRequestHandler):

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_GET(self):
        cleanup_old_uploads()

        if self.path == "/":
            self.send_json({
                "status": "ok",
                "service": "Video Dubbing Backend"
            })
            return

        if self.path == "/dub":
            self.send_json({
                "status": "ready",
                "message": "Video dubbing pipeline ready"
            })
            return

        if self.path.startswith("/output/"):
            filename = os.path.basename(self.path[len("/output/"):])
            file_path = os.path.join(UPLOAD_DIR, filename)

            if not os.path.isfile(file_path):
                self.send_json({
                    "error": "Output file not found"
                }, 404)
                return

            content_type = "video/mp4"
            if filename.endswith(".mp3"):
                content_type = "audio/mpeg"
            elif filename.endswith(".wav"):
                content_type = "audio/wav"
            elif filename.endswith(".txt"):
                content_type = "text/plain; charset=utf-8"

            elif filename.endswith(".srt"):
                content_type = "application/x-subrip; charset=utf-8"

            file_size = os.path.getsize(file_path)

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Content-Disposition", 'inline; filename="' + filename + '"')
            self.end_headers()

            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

            return

        self.send_json({
            "error": "Not found"
        }, 404)

    def do_POST(self):
        cleanup_old_uploads()
        print("POST REQUEST:", self.path, flush=True)

        # TRANSLATION + TTS ENDPOINT
        if self.path == "/translate-tts":
            content_length = int(
                self.headers.get("Content-Length", "0")
            )

            if content_length <= 0:
                self.send_json(
                    {"error": "Empty request"},
                    400
                )
                return

            body = self.rfile.read(content_length)

            try:
                data = json.loads(
                    body.decode("utf-8")
                )
            except Exception:
                self.send_json(
                    {"error": "Invalid JSON"},
                    400
                )
                return

            transcript = str(
                data.get("transcript", "")
            ).strip()

            segments = data.get("segments", [])
            srt_content = str(
                data.get("srt_content", "")
            ).strip()

            if not isinstance(segments, list):
                segments = []

            direction = str(
                data.get("direction", "ta-en")
            ).strip().lower()

            role = str(
                data.get("role", "Other")
            ).strip()

            voice_mode = str(
                data.get("voice_mode", "multi")
            ).strip().lower()

            language_directions = {
                "en": ("eng_Latn", "English"),
                "es": ("spa_Latn", "Spanish"),
                "ta": ("tam_Taml", "Tamil"),
                "hi": ("hin_Deva", "Hindi"),
                "zh": ("zho_Hans", "Chinese"),
                "fr": ("fra_Latn", "French"),
                "pt": ("por_Latn", "Portuguese"),
                "de": ("deu_Latn", "German"),
                "ja": ("jpn_Jpan", "Japanese"),
                "ko": ("kor_Hang", "Korean"),
            }

            if "-" not in direction:
                self.send_json(
                    {"error": "Invalid direction: " + direction},
                    400
                )
                return

            src_code, tgt_code = direction.split("-", 1)

            if (
                src_code not in language_directions
                or tgt_code not in language_directions
            ):
                self.send_json(
                    {"error": "Unsupported direction: " + direction},
                    400
                )
                return

            src_lang = language_directions[src_code][0]
            tgt_lang = language_directions[tgt_code][0]
            tts_label = language_directions[tgt_code][1]

            if voice_mode == "one":
                one_voice_map = {
                    "en": "en-US-AndrewNeural",
                    "es": "es-ES-AlvaroNeural",
                    "ta": "ta-IN-ValluvarNeural",
                    "hi": "hi-IN-MadhurNeural",
                    "zh": "zh-CN-YunjianNeural",
                    "fr": "fr-FR-HenriNeural",
                    "pt": "pt-BR-AntonioNeural",
                    "de": "de-DE-ChristophNeural",
                    "ja": "ja-JP-KeitaNeural",
                    "ko": "ko-KR-InJoonNeural",
                }

                tts_voice = one_voice_map.get(
                    tgt_code,
                    one_voice_map["en"]
                )
            else:
                tts_voice = get_multivoice_voice(
                    role,
                    direction
                )

            if not transcript:
                self.send_json(
                    {"error": "Transcript is empty"},
                    400
                )
                return

            transcript = clean_transcript(transcript)

            try:
                log_memory("TRANSLATION/TTS START")
                print(
                    "TRANSLATION/TTS: processing timestamped segments...",
                    flush=True
                )

                if srt_content:
                    import re

                    def parse_srt_timestamp(value):
                        value = value.strip().replace(",", ".")
                        parts = value.split(":")
                        if len(parts) != 3:
                            raise ValueError(
                                f"Invalid SRT timestamp: {value}"
                            )
                        hours = float(parts[0])
                        minutes = float(parts[1])
                        seconds = float(parts[2])
                        return hours * 3600 + minutes * 60 + seconds

                    srt_segments = []
                    blocks = re.split(
                        r"\n\s*\n",
                        srt_content.replace("\r\n", "\n").replace("\r", "\n").strip()
                    )

                    for block in blocks:
                        lines = [
                            line.strip()
                            for line in block.split("\n")
                            if line.strip()
                        ]

                        if len(lines) < 3:
                            continue

                        timing_index = 1
                        if "-->" not in lines[timing_index]:
                            continue

                        timing = lines[timing_index]
                        start_text, end_text = [
                            part.strip()
                            for part in timing.split("-->", 1)
                        ]

                        try:
                            start = parse_srt_timestamp(start_text)
                            end = parse_srt_timestamp(end_text)
                        except Exception:
                            continue

                        text = " ".join(lines[timing_index + 1:]).strip()

                        if text and end > start:
                            srt_segments.append({
                                "id": len(srt_segments),
                                "start": start,
                                "end": end,
                                "text": text
                            })

                    if srt_segments:
                        segments = srt_segments
                        print(
                            f"TRANSLATION/TTS: using SRT timing master ({len(segments)} segments)",
                            flush=True
                        )

                usable_segments = []

                for seg in segments:
                    if not isinstance(seg, dict):
                        continue

                    seg_text = str(
                        seg.get("text", "")
                    ).strip()

                    if seg_text:
                        usable_segments.append(seg)

                if not usable_segments and transcript:
                    print(
                        "TRANSLATION/TTS: no usable segments; "
                        "using transcript fallback",
                        flush=True
                    )

                    usable_segments = [{
                        "id": 0,
                        "start": 0.0,
                        "end": 999999.0,
                        "text": transcript
                    }]

                if not usable_segments:
                    raise RuntimeError(
                        "Transcript and timestamped segments are both empty"
                    )

                print(
                    f"TRANSLATION/TTS: usable segments = "
                    f"{len(usable_segments)}",
                    flush=True
                )

                tts_name, translated_segments = (
                    build_timestamped_dubbed_audio(
                        usable_segments,
                        src_lang=src_lang,
                        tgt_lang=tgt_lang,
                        voice=tts_voice,
                        voice_mode=voice_mode,
                        direction=direction
                    )
                )

                translated_text = "\n".join(
                    item["translated_text"]
                    for item in translated_segments
                )

                if not translated_text:
                    raise RuntimeError(
                        "Translation returned empty text"
                    )

                translated_srt_name = (
                    f"translated_{uuid.uuid4().hex}.srt"
                )
                translated_srt_path = os.path.join(
                    UPLOAD_DIR, translated_srt_name
                )

                def translated_srt_time(seconds):
                    milliseconds = round(float(seconds) * 1000)
                    hours = milliseconds // 3600000
                    minutes = (milliseconds % 3600000) // 60000
                    seconds_part = (milliseconds % 60000) // 1000
                    millis = milliseconds % 1000
                    return (
                        f"{hours:02}:{minutes:02}:"
                        f"{seconds_part:02},{millis:03}"
                    )

                with open(
                    translated_srt_path, "w", encoding="utf-8"
                ) as f:
                    for index, item in enumerate(translated_segments, 1):
                        text = str(
                            item.get("translated_text", "")
                        ).strip()
                        if not text:
                            continue

                        start = translated_srt_time(item.get("start", 0))
                        end = translated_srt_time(item.get("end", 0))
                        f.write(
                            f"{index}\n{start} --> {end}\n{text}\n\n"
                        )

                print(
                    f"TRANSLATED SRT CREATED: {translated_srt_name}",
                    flush=True
                )

                print(
                    "TTS: timestamped dubbed audio ready",
                    flush=True
                )

                self.send_json({
                    "status": "translated_tts",
                    "translated_text":
                        translated_text,
                    "segments":
                        translated_segments,
                    "translated_srt_file": translated_srt_name,
                    "translated_srt_url": "/output/" + translated_srt_name,
                    "tts_file":
                        tts_name,
                    "tts_url":
                        "/output/" + tts_name
                })

            except Exception as e:
                print(
                    "TRANSLATION/TTS ERROR:",
                    repr(e),
                    flush=True
                )
                self.send_json({
                    "status": "error",
                    "stage": "translation_tts",
                    "error": str(e)
                }, 500)

            return

        # VIDEO + TTS MERGE ENDPOINT
        if self.path == "/merge-video-audio":
            content_length = int(
                self.headers.get("Content-Length", "0")
            )

            if content_length <= 0:
                self.send_json(
                    {"error": "Empty request"},
                    400
                )
                return

            try:
                data = json.loads(
                    self.rfile.read(content_length).decode("utf-8")
                )
            except Exception:
                self.send_json(
                    {"error": "Invalid JSON"},
                    400
                )
                return

            video_file = str(
                data.get("video_file", "")
            ).strip()

            tts_file = str(
                data.get("tts_file", "")
            ).strip()

            if not video_file or not tts_file:
                self.send_json(
                    {
                        "error": "video_file and tts_file are required"
                    },
                    400
                )
                return

            video_path = os.path.join(
                UPLOAD_DIR,
                os.path.basename(video_file)
            )

            tts_path = os.path.join(
                UPLOAD_DIR,
                os.path.basename(tts_file)
            )

            if not os.path.exists(video_path):
                self.send_json(
                    {"error": "Video file not found"},
                    404
                )
                return

            if not os.path.exists(tts_path):
                self.send_json(
                    {"error": "TTS file not found"},
                    404
                )
                return

            dubbed_name = (
                "dubbed_" +
                uuid.uuid4().hex +
                ".mp4"
            )

            dubbed_path = os.path.join(
                UPLOAD_DIR,
                dubbed_name
            )

            try:
                print(
                    "FFMPEG: merging video + TTS...",
                    flush=True
                )

                merge_video_audio(
                    video_path,
                    tts_path,
                    dubbed_path
                )

                print(
                    "DUBBED VIDEO OK:",
                    dubbed_path,
                    flush=True
                )

                self.send_json({
                    "status": "merged",
                    "dubbed_video": dubbed_name,
                    "dubbed_video_url":
                        "/output/" + dubbed_name
                })

            except Exception as e:
                print(
                    "MERGE ERROR:",
                    repr(e),
                    flush=True
                )

                self.send_json({
                    "status": "error",
                    "stage": "merge",
                    "error": str(e)
                }, 500)

            return

        # TRANSCRIPTION AUDIO ENDPOINT
        if self.path == "/transcribe":
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                self.send_json({"error": "Empty audio upload"}, 400)
                return

            marker = self.headers.get("Content-Type", "")
            if "boundary=" not in marker:
                self.send_json({"error": "Multipart boundary missing"}, 400)
                return

            boundary = marker.split("boundary=", 1)[-1].strip().strip('"').encode()

            print("TRANSCRIBE HEADERS:", {
                "Content-Length": content_length,
                "Content-Type": marker,
                "Transfer-Encoding": self.headers.get("Transfer-Encoding"),
                "Expect": self.headers.get("Expect")
            }, flush=True)

            # Read multipart body once.
            # Keep the existing Android multipart format compatible.
            print(f"TRANSCRIBE: waiting for body, Content-Length={content_length}", flush=True)
            body = self.rfile.read(content_length)
            print(f"TRANSCRIBE: body received, bytes={len(body)}", flush=True)

            audio_data = None
            video_data = None
            srt_data = None

            for part in body.split(b"--" + boundary):
                header_end = part.find(b"\r\n\r\n")

                if header_end == -1:
                    continue

                headers = part[:header_end]
                content = part[header_end + 4:]

                # Remove only multipart CRLF/boundary padding.
                if content.endswith(b"\r\n"):
                    content = content[:-2]
                if content.endswith(b"--"):
                    content = content[:-2]
                if content.endswith(b"\r\n"):
                    content = content[:-2]

                if b'name="audio"' in headers:
                    audio_data = content

                elif b'name="video"' in headers:
                    video_data = content
                elif b'name="srt"' in headers:
                    srt_data = content

            if not audio_data:
                self.send_json({
                    "error": "Audio field not found; expected field name audio"
                }, 400)
                return

            audio_name = f"audio_{uuid.uuid4().hex}.wav"
            audio_path = os.path.join(UPLOAD_DIR, audio_name)
            transcript_path = audio_path + ".txt"
            srt_name = ""
            srt_path = ""

            if srt_data:
                srt_name = f"subtitle_{uuid.uuid4().hex}.srt"
                srt_path = os.path.join(UPLOAD_DIR, srt_name)
                with open(srt_path, "wb") as f:
                    f.write(srt_data)
                print(f"SRT UPLOAD OK: {srt_name}", flush=True)


            video_name = ""
            video_path = ""

            if video_data:
                video_name = f"video_{uuid.uuid4().hex}.mp4"
                video_path = os.path.join(UPLOAD_DIR, video_name)

                with open(video_path, "wb") as f:
                    f.write(video_data)

                print(
                    f"VIDEO UPLOAD OK: {video_name} ({len(video_data)} bytes)",
                    flush=True
                )

            with open(audio_path, "wb") as f:
                f.write(audio_data)

            print(
                f"AUDIO UPLOAD OK: {audio_name} ({len(audio_data)} bytes)",
                flush=True
            )

            # Normalize uploaded audio for Groq Whisper.
            # Android may send the source audio at arbitrary sample rate/channels.
            normalized_audio_path = audio_path + ".16k.wav"

            ffmpeg_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                audio_path,
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                normalized_audio_path
            ]

            ffmpeg_result = subprocess.run(
                ffmpeg_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            if ffmpeg_result.returncode != 0:
                raise RuntimeError(
                    "Audio normalization failed: " +
                    ffmpeg_result.stderr[-2000:]
                )

            audio_path = normalized_audio_path

            try:
                groq_segments = []

                if GROQ_API_KEY:
                    transcription_mode = "GROQ"
                    print("TRANSCRIPTION MODE: GROQ", flush=True)

                    groq_result = transcribe_with_groq_chunked(audio_path)

                    if not groq_result:
                        raise RuntimeError("Groq transcription returned empty result")

                    transcript = str(
                        getattr(groq_result, "text", "") or ""
                    ).strip()

                    if not transcript:
                        raise RuntimeError("Groq transcription text is empty")

                    groq_segments = getattr(
                        groq_result, "segments", None
                    ) or []

                    def groq_segment_value(seg, key, default=""):
                        if isinstance(seg, dict):
                            return seg.get(key, default)
                        return getattr(seg, key, default)

                    print(
                        f"GROQ: received {len(groq_segments)} timestamped segments",
                        flush=True
                    )

                else:
                    transcription_mode = "LOCAL_WHISPER"
                    print("TRANSCRIPTION MODE: LOCAL WHISPER", flush=True)

                    whisper_cmd = [
                        WHISPER_BIN, "-m", WHISPER_MODEL,
                        "-f", audio_path, "-l", "ta",
                        "-otxt", "-nt",
                        "--prompt",
                        "இது ஒரு தமிழ் திரைப்பட உரையாடல். கதாபாத்திரங்கள் தமிழில் பேசுகிறார்கள்."
                    ]

                    result = subprocess.run(
                        whisper_cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True
                    )

                    if result.returncode != 0:
                        raise RuntimeError(
                            "Whisper transcription failed: " + result.stdout[-2000:]
                        )

                    if not os.path.exists(transcript_path):
                        raise RuntimeError("Whisper transcript file was not created")

                    with open(transcript_path, "r", encoding="utf-8") as f:
                        transcript = f.read().strip()

                    if not transcript:
                        raise RuntimeError("Transcript is empty")

                with open(transcript_path, "w", encoding="utf-8") as f:
                    f.write(transcript)

                print("TRANSCRIPT:", flush=True)
                print(transcript, flush=True)

                srt_name = ""

                if transcription_mode == "GROQ" and groq_segments:
                    def srt_time(seconds):
                        milliseconds = round(float(seconds) * 1000)
                        hours = milliseconds // 3600000
                        minutes = (milliseconds % 3600000) // 60000
                        seconds_part = (milliseconds % 60000) // 1000
                        millis = milliseconds % 1000
                        return f"{hours:02}:{minutes:02}:{seconds_part:02},{millis:03}"

                    srt_name = f"original_{uuid.uuid4().hex}.srt"
                    srt_path = os.path.join(UPLOAD_DIR, srt_name)

                    with open(srt_path, "w", encoding="utf-8") as f:
                        for index, seg in enumerate(groq_segments, 1):
                            text = str(groq_segment_value(seg, "text", "")).strip()
                            if not text:
                                continue
                            start = srt_time(groq_segment_value(seg, "start", 0))
                            end = srt_time(groq_segment_value(seg, "end", 0))
                            f.write(f"{index}\n{start} --> {end}\n{text}\n\n")

                    print(f"ORIGINAL SRT CREATED: {srt_name}", flush=True)

                response_data = {
                    "status": "transcribed",
                    "transcript": transcript,
                    "transcript_file": os.path.basename(transcript_path),
                    "transcription_mode": transcription_mode,
                    "srt_file": srt_name,
                    "srt_url": "/output/" + srt_name if srt_name else "",
                    "srt_content": open(srt_path, "r", encoding="utf-8").read() if srt_name else "",
                    "video_file": video_name
                }

                if transcription_mode == "GROQ":
                    response_data["segments"] = [
                        {
                            "id": int(groq_segment_value(seg, "id", 0)),
                            "start": float(groq_segment_value(seg, "start", 0)),
                            "end": float(groq_segment_value(seg, "end", 0)),
                            "text": str(groq_segment_value(seg, "text", "")).strip()
                        }
                        for seg in (groq_segments or [])
                    ]

                self.send_json(response_data)

            except Exception as e:
                print("TRANSCRIPTION ERROR:", repr(e), flush=True)

                self.send_json({
                    "status": "error",
                    "stage": "transcription",
                    "error": str(e)
                }, 500)

            return

        if self.path != "/dub":
            self.send_json({
                "error": "Not found"
            }, 404)
            return

        content_length = int(
            self.headers.get("Content-Length", "0")
        )

        if content_length <= 0:
            self.send_json({
                "error": "Empty upload"
            }, 400)
            return

        video_name = f"video_{uuid.uuid4().hex}.mp4"
        video_path = os.path.join(
            UPLOAD_DIR,
            video_name
        )

        audio_name = video_name.replace(
            ".mp4",
            ".wav"
        )

        audio_path = os.path.join(
            UPLOAD_DIR,
            audio_name
        )

        transcript_name = audio_name + ".txt"

        transcript_path = os.path.join(
            UPLOAD_DIR,
            transcript_name
        )

        body = self.rfile.read(content_length)

        marker = self.headers.get("Content-Type", "")
        boundary = marker.split("boundary=", 1)[-1].encode()

        parts = body.split(b"--" + boundary)

        video_data = None

        for part in parts:
            if b'name="video"' in part:
                    header_end = part.find(b"\r\n\r\n")
                    if header_end != -1:
                        video_data = part[header_end + 4:]
                        video_data = video_data.rstrip(b"\r\n-")
                        break

        if not video_data:
            self.send_json({
                "error": "Video upload field not found"
            }, 400)
            return

        with open(video_path, "wb") as f:
            f.write(video_data)

        print("UPLOAD: OK")
        print("Saved bytes:", os.path.getsize(video_path))

        # -----------------------------
        # 2. EXTRACT AUDIO
        # -----------------------------

        print("FFMPEG: extracting audio...")

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            audio_path
        ]

        ffmpeg_result = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if ffmpeg_result.returncode != 0:

            print("FFMPEG ERROR")
            print(ffmpeg_result.stderr[-3000:])

            self.send_json({
                "status": "error",
                "stage": "audio_extraction",
                "error": "FFmpeg audio extraction failed",
                "details": ffmpeg_result.stderr[-3000:]
            }, 500)

            return

        print("FFMPEG: OK")

        # -----------------------------
        # 3. TRANSCRIPTION
        # -----------------------------

        if GROQ_API_KEY:
            print("GROQ: transcribing...")
            try:
                transcript = transcribe_with_groq(audio_path)
                transcript = str(transcript).strip()

                with open(
                    transcript_path,
                    "w",
                    encoding="utf-8"
                ) as f:
                    f.write(transcript)

                print("GROQ TRANSCRIPT:")
                print(transcript)

            except Exception as e:
                print("GROQ TRANSCRIPTION ERROR:", repr(e))

                self.send_json({
                    "status": "error",
                    "stage": "groq_transcription",
                    "error": str(e)
                }, 500)

                return

        else:
            print("WHISPER: transcribing...")

            whisper_cmd = [
                WHISPER_BIN,
                "-m",
                WHISPER_MODEL,
                "-f",
                audio_path,
                "-l",
                "ta",
                "-otxt",
                "-nt",
                "--prompt",
                "இது ஒரு தமிழ் திரைப்பட உரையாடல். கதாபாத்திரங்கள் தமிழில் பேசுகிறார்கள்."
            ]

            whisper_result = subprocess.run(
                whisper_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            print(whisper_result.stdout)

            if whisper_result.returncode != 0:
                self.send_json({
                    "status": "error",
                    "stage": "whisper",
                    "error": "Whisper transcription failed"
                }, 500)

                return

        # -----------------------------
        # 4. READ TRANSCRIPT
        # -----------------------------

        if not os.path.exists(transcript_path):

            self.send_json({
                "status": "error",
                "stage": "transcript",
                "error": "Transcript file not created"
            }, 500)

            return

        with open(
            transcript_path,
            "r",
            encoding="utf-8"
        ) as f:

            transcript = f.read().strip()

        print("TRANSCRIPT:")
        print(transcript)

        transcript = clean_transcript(transcript)

        print("CLEANED TRANSCRIPT:")
        print(transcript)

        # -----------------------------
        # 5. TRANSLATION
        # -----------------------------
        print("TRANSLATION: translating...")
        try:
            translated_text = translate_movie_dialogue(
                transcript,
                src_lang="tam_Taml",
                tgt_lang="eng_Latn"
            )
            if not translated_text or not translated_text.strip():
                raise RuntimeError("Translation returned empty text")
            print("TRANSLATED TEXT:")
            print(translated_text)
        except Exception as e:
            print("TRANSLATION ERROR:", repr(e))
            self.send_json({
                "status": "error",
                "stage": "translation",
                "error": str(e)
            }, 500)
            return

        print("TRANSLATED TEXT:")
        print(translated_text)

        # -----------------------------
        # 6. TTS
        # -----------------------------
        print("TTS: generating English voice...")

        tts_name = os.path.splitext(video_name)[0] + "_tts.mp3"
        tts_path = os.path.join(UPLOAD_DIR, tts_name)

        try:
            synthesize_tts(
                translated_text,
                tts_path,
                voice="en-US-JennyNeural"
            )
        except Exception as e:
            print("TTS ERROR:", repr(e))
            self.send_json({
                "status": "error",
                "stage": "tts",
                "error": str(e)
            }, 500)
            return

        print("TTS OK:", tts_path)

        # -----------------------------
        # 7. VIDEO + TTS MERGE
        # -----------------------------
        print("FFMPEG: merging dubbed audio with video...")

        dubbed_name = os.path.splitext(video_name)[0] + "_dubbed.mp4"
        dubbed_path = os.path.join(UPLOAD_DIR, dubbed_name)

        try:
            merge_video_audio(
                video_path,
                tts_path,
                dubbed_path
            )
        except Exception as e:
            print("MERGE ERROR:", repr(e))
            self.send_json({
                "status": "error",
                "stage": "merge",
                "error": str(e)
            }, 500)
            return

        print("DUBBED VIDEO OK:", dubbed_path)

        # -----------------------------
        # 8. RESPONSE
        # -----------------------------

        self.send_json({

            "status": "dubbed",

            "video": video_name,

            "audio": audio_name,

            "transcript_file": transcript_name,

            "transcript": transcript,

            "translated_text": translated_text,

            "tts_file": tts_name,

            "dubbed_video": dubbed_name,

            "message": "Video uploaded, audio extracted, translated, TTS generated and dubbed video created"

        })

    def log_message(self, format, *args):
        print(format % args)


if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", "8081"))

    server = ThreadingHTTPServer(
        ("0.0.0.0", PORT),
        Handler
    )

    print("")
    print("======================================")
    print(" Video Dubbing Backend")
    print(f" http://0.0.0.0:{PORT}")
    print("======================================")
    print("")

    server.serve_forever()
