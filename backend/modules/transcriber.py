import os
import shutil
import subprocess

import whisper


def _ensure_ffmpeg_on_path() -> None:
    """Ensure ffmpeg is available to Whisper.

    - If env var FFMPEG_BIN is set, prepend it to PATH.
    - Otherwise rely on system PATH.
    - If still not found, raise a clear error with setup instructions.
    """
    ffmpeg_env_dir = os.environ.get("FFMPEG_BIN", "").strip()
    if ffmpeg_env_dir:
        os.environ["PATH"] = ffmpeg_env_dir + os.pathsep + os.environ.get("PATH", "")

    # Quick existence check
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return

    # One more attempt: run to capture potential errors
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return
    except Exception:
        raise RuntimeError(
            "FFmpeg not found. Install FFmpeg and ensure it's on PATH, or set the FFMPEG_BIN environment variable to the FFmpeg bin directory."
        )


_ensure_ffmpeg_on_path()

# Load the Whisper model once at import
model = whisper.load_model("base")


def transcribe_audio(audio_path: str) -> str:
    result = model.transcribe(audio_path)
    return result["text"]
