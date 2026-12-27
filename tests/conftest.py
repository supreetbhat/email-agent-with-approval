import os

# The tests never call a real model, but the Gemini client needs a key to start.
os.environ.setdefault("GOOGLE_API_KEY", "not-a-real-key")
