"""
AI-Based Crop Recommendation System Using Machine Learning
Flask Web Application - v2
Features: Tamil/English toggle, crop details card, PDF report download,
Top-3 recommendations with confidence, NPK fertilizer suggestion.
Run local: python app.py  |  Render: gunicorn app:app (PORT env)
"""
import io
import os
from datetime import date

import joblib
import numpy as np
from flask import Flask, render_template, request, send_file

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_URL = "https://crop-recommendation-system-enxi.onrender.com/"

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

# field, label EN, label TA, min, max, unit
FIELDS = [
    ("N", "Nitrogen (N)", "நைட்ரஜன் (N)", 0, 200, "kg/ha"),
    ("P", "Phosphorus (P)", "பாஸ்பரஸ் (P)", 0, 200, "kg/ha"),
    ("K", "Potassium (K)", "பொட்டாசியம் (K)", 0, 250, "kg/ha"),
    ("temperature", "Temperature", "வெப்பநிலை", 0, 50, "°C"),
    ("humidity", "Humidity", "ஈரப்பதம்", 0, 100, "%"),
    ("ph", "Soil pH", "மண் pH", 0, 14, ""),
    ("rainfall", "Rainfall", "மழைப்பொழிவு", 0, 400, "mm"),
]

TEXT = {
    "en": {
        "title": "AI-Based Crop Recommendation System",
        "subtitle": "Using Machine Learning",
        "form_title": "🌱 Enter Soil & Weather Details",
        "hint": "Enter your soil nutrients and weather values. The system recommends the Top 3 suitable crops with confidence %.",
        "range": "Range",
        "button": "🔍 Recommend Crop",
        "recommended": "✅ Recommended Crop:",
        "top3": "Top 3 Crop Recommendations",
        "details": "Crop Details",
        "season": "Season", "water": "Water Need", "duration": "Duration", "tip": "Tip",
        "fertilizer": "🧪 Fertilizer Suggestion (NPK Level Based)",
        "note": "Note: This is a general advisory. For the final decision, follow your soil test report and agriculture officer advice.",
        "sample": "🧪 Sample Test Values (Try These)",
        "crop": "Crop", "temp": "Temp (°C)", "hum": "Humidity (%)", "rain": "Rainfall (mm)",
        "pdf": "📄 Download PDF Report",
        "footer": "Dataset: 2,200 records · 22 crops · 7 features · Random Forest Accuracy: 99.55%",
        "err_num": "enter a correct number.", "err_range": "enter within range",
    },
    "ta": {
        "title": "AI அடிப்படையிலான பயிர் பரிந்துரை அமைப்பு",
        "subtitle": "இயந்திரக் கற்றல் (Machine Learning) மூலம்",
        "form_title": "🌱 மண் & வானிலை விவரங்களை உள்ளிடுங்கள்",
        "hint": "உங்கள் நிலத்தின் மண் சத்துகள் மற்றும் வானிலை மதிப்புகளை உள்ளிடுங்கள். அமைப்பு நம்பிக்கை சதவீதத்துடன் சிறந்த 3 பயிர்களைப் பரிந்துரைக்கும்.",
        "range": "வரம்பு",
        "button": "🔍 பயிரைப் பரிந்துரை",
        "recommended": "✅ பரிந்துரைக்கப்பட்ட பயிர்:",
        "top3": "சிறந்த 3 பயிர் பரிந்துரைகள்",
        "details": "பயிர் விவரங்கள்",
        "season": "பருவம்", "water": "நீர் தேவை", "duration": "கால அளவு", "tip": "குறிப்பு",
        "fertilizer": "🧪 உரப் பரிந்துரை (NPK அளவின் அடிப்படையில்)",
        "note": "குறிப்பு: இது ஒரு பொதுவான ஆலோசனை மட்டுமே. இறுதி முடிவுக்கு மண் பரிசோதனை அறிக்கை மற்றும் வேளாண் அலுவலர் ஆலோசனையைப் பின்பற்றுங்கள்.",
        "sample": "🧪 மாதிரி சோதனை மதிப்புகள் (முயற்சி செய்யுங்கள்)",
        "crop": "பயிர்", "temp": "வெப்பநிலை (°C)", "hum": "ஈரப்பதம் (%)", "rain": "மழை (mm)",
        "pdf": "📄 PDF அறிக்கையைப் பதிவிறக்கு",
        "footer": "தரவுத்தொகுப்பு: 2,200 பதிவுகள் · 22 பயிர்கள் · 7 அம்சங்கள் · Random Forest துல்லியம்: 99.55%",
        "err_num": "சரியான எண்ணை உள்ளிடுங்கள்.", "err_range": "வரம்புக்குள் உள்ளிடுங்கள்",
    },
}

# key (model label lower) -> emoji, tamil, season, water, duration, tip
CROP_DETAILS = {
    "rice": ("🌾", "நெல்", "Kharif / Samba", "High", "120-150 days", "Keep 2-5 cm standing water in the field."),
    "maize": ("🌽", "சோளம் / மக்காச்சோளம்", "Kharif & Rabi", "Medium", "90-110 days", "Avoid water stagnation; good drainage is important."),
    "chickpea": ("🫘", "கொண்டைக்கடலை", "Rabi (winter)", "Low", "90-120 days", "Sow after monsoon; excess moisture harms the crop."),
    "kidneybeans": ("🫘", "ராஜ்மா / சிவப்பு பீன்ஸ்", "Kharif", "Medium", "90-120 days", "Needs cool climate and well-drained soil."),
    "pigeonpeas": ("🌿", "துவரை", "Kharif", "Low", "150-180 days", "Drought tolerant; good for dryland farming."),
    "mothbeans": ("🌱", "மோத் பீன்ஸ்", "Kharif", "Low", "75-90 days", "Grows well in sandy, low-rainfall areas."),
    "mungbean": ("🟢", "பாசிப்பயறு", "Kharif & Summer", "Low", "60-75 days", "Short duration crop; fixes nitrogen in soil."),
    "blackgram": ("⚫", "உளுந்து", "Kharif & Rabi", "Low", "70-90 days", "Good rotation crop; improves soil fertility."),
    "lentil": ("🟠", "மசூர் பருப்பு", "Rabi (winter)", "Low", "100-120 days", "Needs cool weather during growth."),
    "pomegranate": ("🍎", "மாதுளை", "Year-round (perennial)", "Medium", "3-4 years to full yield", "Prune regularly; drip irrigation works best."),
    "banana": ("🍌", "வாழை", "Year-round", "High", "11-14 months", "Needs rich soil and regular watering."),
    "mango": ("🥭", "மாம்பழம்", "Summer harvest (perennial)", "Medium", "5-8 years to full yield", "Avoid waterlogging; flowering needs dry spell."),
    "grapes": ("🍇", "திராட்சை", "Winter pruning crop", "Medium", "2-3 years to yield", "Needs support structure and regular pruning."),
    "watermelon": ("🍉", "தர்பூசணி", "Summer", "Medium", "80-100 days", "Sandy loam soil gives best sweetness."),
    "muskmelon": ("🍈", "முலாம்பழம்", "Summer", "Medium", "75-90 days", "Warm sunny weather improves fruit quality."),
    "apple": ("🍏", "ஆப்பிள்", "Winter (hill areas)", "Medium", "4-6 years to yield", "Needs cold climate; suitable for hill regions."),
    "orange": ("🍊", "ஆரஞ்சு", "Winter harvest (perennial)", "Medium", "3-5 years to yield", "Well-drained soil; avoid excess irrigation."),
    "papaya": ("🧡", "பப்பாளி", "Year-round", "Medium", "9-12 months", "Fast growing; protect from strong wind."),
    "coconut": ("🥥", "தென்னை", "Year-round (perennial)", "High", "6-8 years to full yield", "Coastal humid climate is ideal."),
    "cotton": ("☁️", "பருத்தி", "Kharif", "Medium", "150-180 days", "Black cotton soil is best; watch for bollworm."),
    "jute": ("🧵", "சணல்", "Kharif", "High", "120-150 days", "Needs high humidity and plenty of water."),
    "coffee": ("☕", "காபி", "Perennial (hill areas)", "Medium", "3-4 years to yield", "Shade-grown in hill areas with good rainfall."),
}


def get_lang(source):
    lang = (source.get("lang") or "en").strip().lower()
    return lang if lang in TEXT else "en"


def fertilizer_suggestion(n, p, k, lang="en"):
    if lang == "ta":
        out = []
        out.append("நைட்ரஜன் (N) குறைவு — யூரியா / இயற்கை உரம் (தொழு உரம், கம்போஸ்ட்) இடுங்கள்." if n < 40 else
                   "நைட்ரஜன் (N) அதிகம் — யூரியா அதிகம் இடாதீர்கள், பயிர் பாதிக்கப்படலாம்." if n > 100 else
                   "நைட்ரஜன் (N) நடுத்தரம் — சரியான அளவில் உள்ளது.")
        out.append("பாஸ்பரஸ் (P) குறைவு — DAP / சூப்பர் பாஸ்பேட் (SSP) இடுங்கள்." if p < 30 else
                   "பாஸ்பரஸ் (P) அதிகம் — பாஸ்பரஸ் உரம் தேவையில்லை." if p > 90 else
                   "பாஸ்பரஸ் (P) நடுத்தரம் — சரியான அளவில் உள்ளது.")
        out.append("பொட்டாசியம் (K) குறைவு — MOP (பொட்டாஷ்) இடுங்கள்." if k < 30 else
                   "பொட்டாசியம் (K) அதிகம் — பொட்டாஷ் உரம் தேவையில்லை." if k > 100 else
                   "பொட்டாசியம் (K) நடுத்தரம் — சரியான அளவில் உள்ளது.")
        return out
    out = []
    out.append("Nitrogen (N) LOW — Urea / organic manure (FYM, compost) add pannunga." if n < 40 else
               "Nitrogen (N) HIGH — Urea adhigam podadheenga, crop damage aagalam." if n > 100 else
               "Nitrogen (N) MEDIUM — Correct level-la iruku.")
    out.append("Phosphorus (P) LOW — DAP / Single Super Phosphate (SSP) add pannunga." if p < 30 else
               "Phosphorus (P) HIGH — Phosphorus fertilizer thevai illa." if p > 90 else
               "Phosphorus (P) MEDIUM — Correct level-la iruku.")
    out.append("Potassium (K) LOW — MOP (Muriate of Potash) add pannunga." if k < 30 else
               "Potassium (K) HIGH — Potash fertilizer thevai illa." if k > 100 else
               "Potassium (K) MEDIUM — Correct level-la iruku.")
    return out


def parse_inputs(form, lang):
    values, errors = {}, []
    t = TEXT[lang]
    for field, label_en, label_ta, minimum, maximum, unit in FIELDS:
        label = label_ta if lang == "ta" else label_en
        raw = (form.get(field, "") or "").strip()
        try:
            value = float(raw)
        except ValueError:
            errors.append(f"{label}: {t['err_num']}")
            continue
        if value < minimum or value > maximum:
            errors.append(f"{label}: {minimum} - {maximum} {unit} {t['err_range']}.")
            continue
        values[field] = value
    return values, errors


def predict_result(values, lang):
    input_data = np.array([[values["N"], values["P"], values["K"], values["temperature"],
                            values["humidity"], values["ph"], values["rainfall"]]])
    probabilities = model.predict_proba(scaler.transform(input_data))[0]
    top3_index = np.argsort(probabilities)[::-1][:3]
    top3 = []
    for i in top3_index:
        key = str(model.classes_[i]).lower()
        emoji, tamil, season, water, duration, tip = CROP_DETAILS.get(
            key, ("🌱", "", "-", "-", "-", "-"))
        top3.append({
            "crop": key.title(), "key": key, "emoji": emoji, "tamil": tamil,
            "season": season, "water": water, "duration": duration, "tip": tip,
            "confidence": round(float(probabilities[i]) * 100, 2),
        })
    return {
        "top3": top3,
        "best_crop": top3[0]["crop"],
        "best": top3[0],
        "fertilizer": fertilizer_suggestion(values["N"], values["P"], values["K"], lang),
        "inputs": values,
    }


def render_home(lang, result=None, error=None, form_values=None):
    return render_template("index.html", fields=FIELDS, result=result, error=error,
                           form_values=form_values or {}, lang=lang, t=TEXT[lang])


@app.route("/")
def home():
    return render_home(get_lang(request.args))


@app.route("/predict", methods=["POST"])
def predict():
    lang = get_lang(request.form)
    values, errors = parse_inputs(request.form, lang)
    if errors:
        return render_home(lang, error=" ".join(errors), form_values=request.form)
    return render_home(lang, result=predict_result(values, lang), form_values=request.form)


@app.route("/download-pdf", methods=["POST"])
def download_pdf():
    """English PDF report (standard fonts cannot render Tamil script reliably)."""
    lang = get_lang(request.form)
    values, errors = parse_inputs(request.form, "en")
    if errors:
        return render_home(lang, error=" ".join(errors), form_values=request.form)
    result = predict_result(values, "en")

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=18 * mm, bottomMargin=18 * mm,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            title="Crop Recommendation Report")
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1x", parent=styles["Title"], textColor=colors.HexColor("#14532d"), fontSize=20)
    h2 = ParagraphStyle("h2x", parent=styles["Heading2"], textColor=colors.HexColor("#0e7c7b"))
    body = styles["BodyText"]
    story = [
        Paragraph("AI-Based Crop Recommendation System", h1),
        Paragraph("Using Machine Learning - Crop Recommendation Report", body),
        Paragraph(f"Date: {date.today().isoformat()} &nbsp;|&nbsp; Live demo: {LIVE_URL}", body),
        Paragraph("AD3811 Project Work | Batch B01 | Antony Salmer A, Abijith B, Meedhun S, Vishva V<br/>"
                  "Supervisor: Dr. K. Ashiq Irphan, HOD AI&amp;DS - Jeppiaar Engineering College", body),
        Spacer(1, 6 * mm),
        Paragraph("Soil &amp; Weather Inputs", h2),
    ]
    rows = [["Parameter", "Value"]]
    for field, label_en, _ta, _mn, _mx, unit in FIELDS:
        rows.append([label_en, f"{values[field]} {unit}".strip()])
    tbl = Table(rows, colWidths=[85 * mm, 60 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b9d8c0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0faf2")]),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [tbl, Spacer(1, 5 * mm),
              Paragraph(f"Recommended Crop: {result['best_crop']}", h2),
              Paragraph("Top 3 Crop Recommendations", h2)]
    rows2 = [["Rank", "Crop", "Confidence"]]
    for idx, item in enumerate(result["top3"], 1):
        rows2.append([str(idx), item["crop"], f"{item['confidence']}%"])
    tbl2 = Table(rows2, colWidths=[25 * mm, 70 * mm, 50 * mm])
    tbl2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e7c7b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b9d8c0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0faf2")]),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    best = result["best"]
    story += [tbl2, Spacer(1, 5 * mm), Paragraph("Crop Details", h2),
              Paragraph(f"<b>{best['crop']}</b><br/>Season: {best['season']}<br/>"
                        f"Water Need: {best['water']}<br/>Duration: {best['duration']}<br/>"
                        f"Tip: {best['tip']}", body),
              Spacer(1, 5 * mm), Paragraph("Fertilizer Suggestion (NPK Level Based)", h2)]
    for tip in result["fertilizer"]:
        story.append(Paragraph(f"- {tip}", body))
    story += [Spacer(1, 6 * mm),
              Paragraph("Note: This is a general advisory. For the final decision, follow your soil "
                        "test report and agriculture officer advice.", body),
              Paragraph("Dataset: 2,200 records, 22 crops, 7 features. Random Forest accuracy: 99.55%.", body)]
    doc.build(story)
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True,
                     download_name="crop-recommendation-report.pdf")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
