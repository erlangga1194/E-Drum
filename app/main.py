from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import analyze

# --- App Initialization ---
app = FastAPI(
    title="E-Drum AI Audio Processor",
    description="A microservice for processing audio files, isolating drum stems, and detecting BPM/beat grids for the Electronic Drum Learning Game.",
    version="0.1.0",
)

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Router Registration ---
app.include_router(analyze.router)


# --- Root Health Check ---
@app.get("/", tags=["Health"])
async def health_check():
    """
    Root endpoint to verify the service is running.
    """
    return {
        "status": "ok",
        "service": "E-Drum AI Audio Processor",
        "version": "0.1.0",
    }
