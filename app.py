import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import google.generativeai as genai
from dotenv import load_dotenv

# -----------------------------
# 1) Load Gemini API key
# -----------------------------
load_dotenv()
GEMINI_API_KEY = "AIzaSyA8eAuNbjKI79K6tgMMzPwj1iWZQ7UjJlo"  # your actual API key

if not GEMINI_API_KEY:
    raise RuntimeError("Gemini API key not found. Please set GEMINI_API_KEY.")

genai.configure(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-2.0-flash-lite"

# -----------------------------
# 2) Prompt configuration
# -----------------------------
PROFILES = {
    "default": {
        "system": (
            "You are HealthBot, an AI assistant that provides general, safe health and diet guidance. "
            "Offer helpful insights, but always remind users to consult a healthcare professional for serious issues."
        ),
        "generation_config": {
            "temperature": 0.6,
            "top_p": 0.9,
            "top_k": 40,
            "max_output_tokens": 512,
        },
    }
}

# -----------------------------
# 3) Flask setup
# -----------------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/chat")
def chat():
    data = request.get_json(force=True)
    user_message = (data.get("message") or "").strip()
    history = data.get("history", [])

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    profile = PROFILES["default"]
    system_instruction = profile["system"]
    generation_config = profile["generation_config"]

    # Prepare message history
    contents = []
    for turn in history[-6:]:
        role = "user" if turn.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [turn.get("text", "")]})
    contents.append({"role": "user", "parts": [user_message]})

    try:
        model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=system_instruction,
            generation_config=generation_config,
        )
        response = model.generate_content(contents)
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
