from flask import Flask, render_template, request
from dotenv import load_dotenv
from groq import Groq
import os

from tools import get_current_time

# Load environment variables
load_dotenv()

# Create Flask app
app = Flask(__name__)

# Create Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Fetch available text models from Groq
model_list = client.models.list().data
text_models = [
    (m.id, m.name)
    for m in model_list
    if "text" in getattr(m, "input_modalities", []) and "text" in getattr(m, "output_modalities", [])
]

available_model_ids = [m_id for m_id, _ in text_models]
model_name_map = {m_id: m_name for m_id, m_name in text_models}

DEFAULT_SIMPLE_MODEL = next(
    (m for m in ["groq/compound-mini", "llama-3.1-8b-instant", "allam-2-7b", "qwen/qwen3-32b"] if m in available_model_ids),
    available_model_ids[0] if available_model_ids else None,
)
DEFAULT_COMPLEX_MODEL = next(
    (m for m in ["llama-3.3-70b-versatile", "qwen/qwen3.6-27b", "meta-llama/llama-4-scout-17b-16e-instruct", "openai/gpt-oss-120b"] if m in available_model_ids),
    available_model_ids[-1] if available_model_ids else None,
)

SIMPLE_MODEL = DEFAULT_SIMPLE_MODEL
COMPLEX_MODEL = DEFAULT_COMPLEX_MODEL

COMPLEX_KEYWORDS = {
    "compare", "explain", "summarize", "analyze", "design", "create", "strategy",
    "reasons", "steps", "process", "difference", "write", "solve", "optimize", "plan",
    "suggest", "recommend", "review", "evaluate", "debug", "generate", "draft"
}

SIMPLE_INDICATORS = {
    "what", "who", "when", "where", "why", "how", "which", "is", "are", "do", "does",
    "did", "can", "could", "should", "would", "define", "meaning of", "meaning",
    "capital", "name", "count", "time", "date", "price", "cost", "city"
}

GREETINGS = {"hi", "hello", "hey", "hiya", "greetings", "good morning", "good afternoon", "good evening"}


def classify_question(message: str) -> str:
    text = message.strip().lower()
    words = text.split()

    if any(text == greeting or text.startswith(greeting + " ") for greeting in GREETINGS):
        return "simple"

    if any(keyword in text for keyword in COMPLEX_KEYWORDS):
        return "complex"

    if len(words) <= 6 and any(text.startswith(indicator + " ") or indicator in text for indicator in SIMPLE_INDICATORS):
        return "simple"

    if len(words) <= 4:
        return "simple"

    return "complex"


def ask_groq_model(model_name: str, message: str) -> str:
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": message
            }
        ],
        model=model_name
    )
    return chat_completion.choices[0].message.content


@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""
    classification = None
    selected_model = None
    actual_model = None
    cascade_note = None

    if request.method == "POST":
        message = request.form["message"]

        if "time" in message.lower():
            answer = "Current Time : " + get_current_time()
            classification = "tool"
            selected_model = "Current Time Tool"
            actual_model = "Current Time Tool"
        else:
            classification = classify_question(message)
            selected_model = SIMPLE_MODEL if classification == "simple" else COMPLEX_MODEL
            chosen_model = request.form.get("model_choice", "auto")

            if chosen_model != "auto" and chosen_model in available_model_ids:
                selected_model = chosen_model

            actual_model = selected_model
            try:
                answer = ask_groq_model(selected_model, message)
            except Exception:
                if selected_model != DEFAULT_COMPLEX_MODEL:
                    actual_model = DEFAULT_COMPLEX_MODEL
                    cascade_note = "The chosen model failed, so the default large model was used."
                    answer = ask_groq_model(actual_model, message)
                else:
                    answer = "Sorry, something went wrong while fetching the answer."

            if selected_model != actual_model:
                cascade_note = f"Selected model was {selected_model}, fallback used {actual_model}."

    return render_template(
        "index.html",
        answer=answer,
        classification=classification,
        selected_model=selected_model,
        actual_model=actual_model,
        cascade_note=cascade_note,
        text_models=text_models,
    )


if __name__ == "__main__":
    app.run(debug=True)