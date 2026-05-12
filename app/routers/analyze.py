"""
Analyze Router

Handles audio file uploads and delegates processing to the audio_processing service.
"""

import os
import uuid
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.services.audio_processing import process_audio_file

router = APIRouter(
    prefix="/analyze",
    tags=["Analyze"],
)


@router.post(
    "/analyze-song",
    summary="Analyze an uploaded audio file",
    description=(
        "Accepts an audio file upload (e.g., MP3, WAV, FLAC), saves it temporarily, "
        "runs audio processing (BPM detection, note timing extraction), "
        "cleans up the temp file, and returns the structured result."
    ),
    response_description="BPM and note timings extracted from the audio file.",
)
async def analyze_song(file: UploadFile = File(...)):
    """
    POST /analyze/analyze-song

    Accepts an audio file, processes it, and returns BPM + note timings.
    """
    # --- 1. Validate file type (basic guard) ---
    ALLOWED_CONTENT_TYPES = {
        "audio/mpeg",
        "audio/wav",
        "audio/x-wav",
        "audio/flac",
        "audio/ogg",
        "audio/mp4",
        "audio/aac",
    }
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported file type: '{file.content_type}'. "
                f"Allowed types: {sorted(ALLOWED_CONTENT_TYPES)}"
            ),
        )

    # --- 2. Save file temporarily to disk ---
    # Use a unique filename to avoid collisions under concurrent requests
    suffix = os.path.splitext(file.filename or "upload")[1] or ".tmp"
    tmp_filename = f"edrum_{uuid.uuid4().hex}{suffix}"
    tmp_path = os.path.join(tempfile.gettempdir(), tmp_filename)

    try:
        contents = await file.read()
        with open(tmp_path, "wb") as tmp_file:
            tmp_file.write(contents)

        # --- 3. Delegate to the processing service ---
        result = await process_audio_file(tmp_path)

    except Exception as exc:
        # Ensure cleanup even if processing fails
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise HTTPException(
            status_code=500,
            detail=f"Audio processing failed: {str(exc)}",
        ) from exc

    finally:
        # --- 4. Clean up the temporary file ---
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # --- 5. Return the result ---
    return JSONResponse(
        status_code=200,
        content={
            "filename": file.filename,
            "content_type": file.content_type,
            "result": result,
        },
    )
