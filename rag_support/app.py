"""
app.py — Entry point. Starts FastAPI backend + Gradio UI together.
"""

import threading
import time
import os
import sys

# ── Load .env FIRST before anything else ──────────────────────────────────────
from dotenv import load_dotenv
load_dotenv(override=True)

# ── Verify API key loaded ──────────────────────────────────────────────────────
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("❌ ERROR: OPENAI_API_KEY not found in .env file!")
    print("   Make sure .env file exists and contains: OPENAI_API_KEY=sk-proj-...")
    sys.exit(1)
else:
    print(f"✅ OpenAI API key loaded: {api_key[:20]}...")

os.environ.setdefault("BACKEND_URL", "http://localhost:8000")

# ── Start FastAPI in background ────────────────────────────────────────────────
import uvicorn

def run_backend():
    try:
        uvicorn.run(
            "backend.main:app",
            host="0.0.0.0",
            port=8000,
            log_level="info",
        )
    except Exception as e:
        print(f"❌ Backend error: {e}")

backend_thread = threading.Thread(target=run_backend, daemon=True)
backend_thread.start()
print("⏳ Waiting for backend to start...")
time.sleep(5)
print("✅ Backend should be ready at http://localhost:8000")

# ── Launch Gradio ──────────────────────────────────────────────────────────────
from frontend.app import build_ui

print("🚀 Starting Gradio UI at http://localhost:7860")
demo = build_ui()
demo.launch(server_name="0.0.0.0", server_port=7860)