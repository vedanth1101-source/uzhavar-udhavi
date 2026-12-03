"""Uzhavar Udhavi demo: a Tamil chat assistant for Tamil Nadu farmers' scheme questions.

Run:  python demo/app.py   (needs ADAPTION_API_KEY)  -> opens http://127.0.0.1:7860
Each answer shows the scheme it used and the similar real farmer questions it learned from.
"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from assistant import Assistant  # noqa: E402

SCHEME_NAMES = {
    "pm_kisan": "PM-KISAN",
    "pm_kisan_maandhan": "PM-KMY (pension)",
    "crop_insurance": "PMFBY crop insurance",
    "kisan_credit_card": "Kisan Credit Card",
    "micro_irrigation": "Drip / sprinkler subsidy",
    "solar_pump": "Solar pumpset subsidy",
    "farm_machinery": "Farm machinery subsidy",
    "soil_health_card": "Soil Health Card",
    "horticulture_subsidy": "Horticulture subsidy",
    "livestock_fisheries": "Livestock & fisheries",
    "other_scheme": "Other schemes",
}
EXAMPLES = [
    "எனக்கு PM-KISAN பணம் இன்னும் வரல, என்ன செய்யணும்?",
    "உளுந்து பயிருக்கு பயிர் காப்பீடு எப்படி பண்றது?",
    "சொட்டு நீர் பாசனத்துக்கு மானியம் எவ்வளவு கிடைக்கும்?",
    "கிசான் கிரெடிட் கார்டு வாங்க என்ன செய்யணும்?",
    "சோலார் பம்ப் செட் மானியம் எப்படி வாங்குறது?",
]

bot = Assistant()


def respond(message: str, history: list) -> str:
    result = bot.answer(message)
    sources = "\n".join(f"- {ex.question}" for ex in result["examples"])
    scheme = SCHEME_NAMES.get(result["scheme"], result["scheme"])
    return f"{result['answer']}\n\n---\n**திட்டம் / Scheme:** {scheme}\n\n**ஒத்த விவசாயி கேள்விகள் / Similar farmer questions:**\n{sources}"


demo = gr.ChatInterface(
    fn=respond,
    title="உழவர் உதவி · Uzhavar Udhavi",
    description=(
        "தமிழ்நாடு விவசாயிகளுக்கான அரசு திட்ட உதவியாளர் — A Tamil assistant for Tamil Nadu farmers' questions on "
        "government schemes. Built from 1,069 real Kisan Call Centre questions, adapted with Adaption, grounded in "
        "official fact sheets. Never share your OTP with anyone."
    ),
    examples=EXAMPLES,
)

if __name__ == "__main__":
    demo.launch()
