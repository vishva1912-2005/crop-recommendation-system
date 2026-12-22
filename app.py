"""
AI-Based Crop Recommendation System Using Machine Learning
Flask Web Application - v7 (Brevo HTTPS OTP + professional UI)
Features: Register (mobile + email OTP)/Login/Forgot-password email OTP/Logout,
per-user History, permanent database
(Neon PostgreSQL via DATABASE_URL, SQLite fallback locally),
Tamil/English toggle, crop details card, PDF report download,
Top-3 recommendations with confidence, NPK fertilizer suggestion.
Run local: python app.py  |  Render: gunicorn app:app (PORT env)
Demo account (panel demo): demo@demo.com / demo1234
"""
import io
import json
import os
import re
import secrets
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from functools import wraps

import joblib
import numpy as np
from flask import (Flask, flash, redirect, render_template, request,
                   send_file, session, url_for)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_URL = "https://crop-recommendation-system-enxi.onrender.com/"

app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-me-on-render")
_db_url = os.environ.get("DATABASE_URL", "").strip()
# Neon gives postgresql:// which SQLAlchemy maps to the psycopg (v3) driver,
# but requirements.txt installs psycopg2-binary. Force the psycopg2 driver
# explicitly, otherwise Render fails: ModuleNotFoundError: No module named 'psycopg'
if _db_url.startswith("postgres://"):
    _db_url = "postgresql+psycopg2://" + _db_url[len("postgres://"):]
elif _db_url.startswith("postgresql://"):
    _db_url = "postgresql+psycopg2://" + _db_url[len("postgresql://"):]
# psycopg2/libpq may not accept Neon's channel_binding parameter; drop it.
_db_url = _db_url.replace("&channel_binding=require", "").replace(
    "?channel_binding=require&", "?").replace("?channel_binding=require", "")
app.config["SQLALCHEMY_DATABASE_URI"] = _db_url or (
    "sqlite:///" + os.path.join(BASE_DIR, "app.db"))
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
# Neon free tier sleeps; pre-ping avoids stale-connection errors after idle.
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"pool_pre_ping": True}
db = SQLAlchemy(app)


class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    mobile = db.Column(db.String(15), nullable=True, index=True)
    is_verified = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    predictions = db.relationship("Prediction", backref="user", lazy=True,
                                  cascade="all, delete-orphan")


class OtpCode(db.Model):
    __tablename__ = "otp_codes"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    purpose = db.Column(db.String(20), default="verify", nullable=False, index=True)
    code_hash = db.Column(db.String(255), nullable=False)
    expires_at = db.Column(db.DateTime, nullable=False)
    attempts = db.Column(db.Integer, default=0, nullable=False)
    used = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))


class Prediction(db.Model):
    __tablename__ = "predictions"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    n = db.Column(db.Float); p = db.Column(db.Float); k = db.Column(db.Float)
    temperature = db.Column(db.Float); humidity = db.Column(db.Float)
    ph = db.Column(db.Float); rainfall = db.Column(db.Float)
    best_crop = db.Column(db.String(80))
    best_confidence = db.Column(db.Float)
    top3_json = db.Column(db.Text)

    @property
    def top3(self):
        try:
            return json.loads(self.top3_json or "[]")
        except (ValueError, TypeError):
            return []


def init_db():
    with app.app_context():
        db.create_all()
        # Migration-safe additive columns for existing Neon v3 users table.
        from sqlalchemy import inspect, text
        cols = {c["name"] for c in inspect(db.engine).get_columns("users")}
        with db.engine.begin() as conn:
            if "mobile" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN mobile VARCHAR(15)"))
            if "is_verified" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN is_verified BOOLEAN DEFAULT FALSE"))
                # v3 users registered before OTP existed; keep them able to login.
                conn.execute(text("UPDATE users SET is_verified = TRUE"))
            otp_cols = {c["name"] for c in inspect(db.engine).get_columns("otp_codes")}
            if "purpose" not in otp_cols:
                with db.engine.begin() as conn:
                    conn.execute(text(
                        "ALTER TABLE otp_codes ADD COLUMN purpose VARCHAR(20) "
                        "DEFAULT 'verify'"))
                    conn.execute(text(
                        "UPDATE otp_codes SET purpose = 'verify' WHERE purpose IS NULL"))
        demo = User.query.filter_by(email="demo@demo.com").first()
        if not demo:
            db.session.add(User(name="Demo Farmer", email="demo@demo.com", mobile="9999999999",
                                is_verified=True,
                                password_hash=generate_password_hash("demo1234")))
        else:
            demo.is_verified = True
            if not demo.mobile:
                demo.mobile = "9999999999"
        db.session.commit()


MOBILE_RE = re.compile(r"^[6-9]\d{9}$")


def normalize_mobile(raw):
    digits = re.sub(r"\D", "", raw or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits


def send_otp_email(user, code, purpose="verify"):
    if os.environ.get("OTP_DEBUG") == "1":
        # Local test only. Never set OTP_DEBUG on Render/production.
        print(f"DEBUG OTP ({purpose}) for {user.email}: {code}", flush=True)
        return
    # Brevo HTTPS API (port 443) - Render Free blocks SMTP ports 25/465/587.
    api_key = os.environ.get("BREVO_API_KEY", "").strip()
    sender_email = os.environ.get("BREVO_SENDER_EMAIL", "").strip()
    sender_name = os.environ.get("BREVO_SENDER_NAME", "Smart Crop AI").strip() or "Smart Crop AI"
    if not api_key or not sender_email:
        raise RuntimeError("Brevo not configured: set BREVO_API_KEY and BREVO_SENDER_EMAIL")
    is_reset = purpose == "reset"
    subject = ("Reset your Crop Recommendation password" if is_reset
               else "Your Crop Recommendation OTP")
    action = "password reset OTP" if is_reset else "email verification OTP"
    text = (f"Vanakkam {user.name},\n\nYour {action} is {code}. "
            "It is valid for 10 minutes. Do not share this OTP with anyone.\n\n"
            "AI-Based Crop Recommendation System")
    payload = json.dumps({
        "sender": {"name": sender_name, "email": sender_email},
        "to": [{"email": user.email, "name": user.name}],
        "subject": subject,
        "textContent": text,
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.brevo.com/v3/smtp/email", data=payload, method="POST",
        headers={"api-key": api_key, "Content-Type": "application/json",
                 "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(f"Brevo email failed: HTTP {resp.status}")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        raise RuntimeError(f"Brevo email failed: HTTP {e.code} {detail}") from e

def create_and_send_otp(user, purpose="verify"):
    OtpCode.query.filter_by(user_id=user.id, purpose=purpose, used=False).update(
        {"used": True})
    code = f"{secrets.randbelow(10000):04d}"
    db.session.add(OtpCode(
        user_id=user.id, purpose=purpose, code_hash=generate_password_hash(code),
        expires_at=datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=10)))
    db.session.commit()
    send_otp_email(user, code, purpose)


init_db()


def current_user():
    uid = session.get("user_id")
    return db.session.get(User, uid) if uid else None


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login", lang=get_lang(request.args),
                                    next=request.path))
        return view(*args, **kwargs)
    return wrapped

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
        "login": "Login", "register": "Register", "logout": "Logout",
        "history": "My History", "home": "Home", "welcome": "Welcome",
        "name": "Full Name", "email": "Email", "password": "Password",
        "login_title": "🔐 Farmer Login", "register_title": "📝 Create Account",
        "no_account": "New user?", "have_account": "Already have an account?",
        "demo_hint": "Panel demo: demo@demo.com / demo1234",
        "mobile": "Mobile Number (10-digit)", "otp": "Email OTP (4-digit)",
        "verify_title": "✉️ Verify Email OTP", "verify": "Verify OTP",
        "resend": "Resend OTP", "otp_sent": "OTP sent to your email. It is valid for 10 minutes.",
        "forgot": "Forgot password?", "forgot_title": "🔑 Forgot Password",
        "forgot_hint": "Enter your registered email. We will send a 4-digit OTP to reset your password.",
        "send_reset_otp": "Send Reset OTP", "reset_title": "🔐 Reset Password",
        "reset_hint": "If this email is registered, a 4-digit OTP has been sent. It is valid for 10 minutes.",
        "new_password": "New Password", "confirm_password": "Confirm New Password",
        "reset_password": "Reset Password", "back_login": "Back to Login",
        "reset_success": "Password changed successfully. Please login with your new password.",
        "history_title": "🕘 My Recommendation History",
        "history_empty": "No recommendations yet. Try one from the Home page!",
        "date": "Date", "inputs": "Inputs (N-P-K, Temp, Humidity, pH, Rainfall)",
        "best": "Best Crop",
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
        "login": "உள்நுழை", "register": "பதிவு செய்", "logout": "வெளியேறு",
        "history": "என் வரலாறு", "home": "முகப்பு", "welcome": "வணக்கம்",
        "name": "முழு பெயர்", "email": "மின்னஞ்சல்", "password": "கடவுச்சொல்",
        "login_title": "🔐 விவசாயி உள்நுழைவு", "register_title": "📝 கணக்கை உருவாக்கு",
        "no_account": "புதிய பயனரா?", "have_account": "ஏற்கனவே கணக்கு உள்ளதா?",
        "demo_hint": "Panel demo: demo@demo.com / demo1234",
        "mobile": "கைபேசி எண் (10 இலக்கம்)", "otp": "மின்னஞ்சல் OTP (4 இலக்கம்)",
        "verify_title": "✉️ மின்னஞ்சல் OTP சரிபார்ப்பு", "verify": "OTP சரிபார்",
        "resend": "OTP மீண்டும் அனுப்பு", "otp_sent": "OTP உங்கள் மின்னஞ்சலுக்கு அனுப்பப்பட்டது. 10 நிமிடங்கள் செல்லுபடியாகும்.",
        "forgot": "கடவுச்சொல் மறந்துவிட்டீர்களா?", "forgot_title": "🔑 கடவுச்சொல் மறந்துவிட்டீர்களா?",
        "forgot_hint": "பதிவு செய்த மின்னஞ்சலை உள்ளிடுங்கள். கடவுச்சொல்லை மாற்ற 4 இலக்க OTP அனுப்புவோம்.",
        "send_reset_otp": "Reset OTP அனுப்பு", "reset_title": "🔐 புதிய கடவுச்சொல் அமை",
        "reset_hint": "இந்த மின்னஞ்சல் பதிவு செய்யப்பட்டிருந்தால், 4 இலக்க OTP அனுப்பப்பட்டுள்ளது. 10 நிமிடங்கள் செல்லுபடியாகும்.",
        "new_password": "புதிய கடவுச்சொல்", "confirm_password": "புதிய கடவுச்சொல்லை மீண்டும் உள்ளிடுங்கள்",
        "reset_password": "கடவுச்சொல்லை மாற்று", "back_login": "Login பக்கத்திற்குத் திரும்பு",
        "reset_success": "கடவுச்சொல் வெற்றிகரமாக மாற்றப்பட்டது. புதிய கடவுச்சொல்லுடன் உள்நுழையுங்கள்.",
        "history_title": "🕘 என் பரிந்துரை வரலாறு",
        "history_empty": "இன்னும் பரிந்துரைகள் இல்லை. முகப்பு பக்கத்தில் முயற்சி செய்யுங்கள்!",
        "date": "தேதி", "inputs": "உள்ளீடுகள் (N-P-K, வெப்பநிலை, ஈரப்பதம், pH, மழை)",
        "best": "சிறந்த பயிர்",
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
                           form_values=form_values or {}, lang=lang, t=TEXT[lang],
                           user=current_user())


@app.route("/register", methods=["GET", "POST"])
def register():
    lang = get_lang(request.form if request.method == "POST" else request.args)
    error = None
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        mobile = normalize_mobile(request.form.get("mobile"))
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        existing = User.query.filter_by(email=email).first()
        if not name or "@" not in email or len(password) < 6:
            error = ("Name, correct email, and password (minimum 6 characters) required."
                     if lang == "en" else
                     "பெயர், சரியான மின்னஞ்சல், கடவுச்சொல் (குறைந்தது 6 எழுத்துகள்) தேவை.")
        elif not MOBILE_RE.match(mobile):
            error = ("Enter a valid 10-digit Indian mobile number starting with 6-9."
                     if lang == "en" else
                     "6-9 இல் தொடங்கும் சரியான 10 இலக்க இந்திய கைபேசி எண்ணை உள்ளிடுங்கள்.")
        elif existing and existing.is_verified:
            error = ("This email is already registered. Please login." if lang == "en"
                     else "இந்த மின்னஞ்சல் ஏற்கனவே பதிவு செய்யப்பட்டுள்ளது. உள்நுழையுங்கள்.")
        elif User.query.filter_by(mobile=mobile).first() and not (
                existing and existing.mobile == mobile):
            error = ("This mobile number is already registered." if lang == "en"
                     else "இந்த கைபேசி எண் ஏற்கனவே பதிவு செய்யப்பட்டுள்ளது.")
        else:
            if existing:  # unverified: update details and resend OTP
                user = existing
                user.name, user.mobile = name, mobile
                user.password_hash = generate_password_hash(password)
            else:
                user = User(name=name, email=email, mobile=mobile, is_verified=False,
                            password_hash=generate_password_hash(password))
                db.session.add(user)
            db.session.commit()
            session["pending_user_id"] = user.id
            try:
                create_and_send_otp(user)
            except Exception:
                app.logger.exception("OTP email failed")
                return render_template("auth.html", mode="verify", lang=lang, t=TEXT[lang],
                                       error=("Account created, but OTP email could not be sent. "
                                              "Check Brevo email settings, then Resend OTP."
                                              if lang == "en" else
                                              "கணக்கு உருவாக்கப்பட்டது, ஆனால் OTP மின்னஞ்சல் அனுப்ப முடியவில்லை. Brevo மின்னஞ்சல் அமைப்பைச் சரிபார்த்து மீண்டும் அனுப்புங்கள்."),
                                       user=None, email=user.email)
            return redirect(url_for("verify_otp", lang=lang))
    return render_template("auth.html", mode="register", lang=lang, t=TEXT[lang],
                           error=error, user=None, email="")


@app.route("/verify-otp", methods=["GET", "POST"])
def verify_otp():
    lang = get_lang(request.form if request.method == "POST" else request.args)
    user = db.session.get(User, session.get("pending_user_id") or 0)
    if not user:
        return redirect(url_for("register", lang=lang))
    if user.is_verified:
        session["user_id"] = user.id
        session.pop("pending_user_id", None)
        return redirect(url_for("home", lang=lang))
    error = None
    if request.method == "POST":
        code = re.sub(r"\D", "", request.form.get("otp") or "")
        record = (OtpCode.query.filter_by(user_id=user.id, purpose="verify", used=False)
                  .order_by(OtpCode.created_at.desc()).first())
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if not record or record.expires_at < now:
            error = ("OTP expired. Please resend OTP." if lang == "en"
                     else "OTP காலாவதியானது. மீண்டும் அனுப்புங்கள்.")
        elif record.attempts >= 5:
            record.used = True
            db.session.commit()
            error = ("Too many wrong attempts. Please resend OTP." if lang == "en"
                     else "பல தவறான முயற்சிகள். OTP மீண்டும் அனுப்புங்கள்.")
        elif len(code) != 4 or not check_password_hash(record.code_hash, code):
            record.attempts += 1
            db.session.commit()
            error = ("Wrong OTP. Please check your email and try again." if lang == "en"
                     else "தவறான OTP. மின்னஞ்சலைச் சரிபார்த்து மீண்டும் முயற்சிக்கவும்.")
        else:
            record.used = True
            user.is_verified = True
            db.session.commit()
            session["user_id"] = user.id
            session.pop("pending_user_id", None)
            return redirect(url_for("home", lang=lang))
    return render_template("auth.html", mode="verify", lang=lang, t=TEXT[lang],
                           error=error, user=None, email=user.email)


@app.route("/resend-otp", methods=["POST"])
def resend_otp():
    lang = get_lang(request.form)
    user = db.session.get(User, session.get("pending_user_id") or 0)
    if not user:
        return redirect(url_for("register", lang=lang))
    error = None
    try:
        create_and_send_otp(user)
    except Exception:
        app.logger.exception("OTP resend failed")
        error = ("OTP email could not be sent. Check Brevo email settings." if lang == "en"
                 else "OTP மின்னஞ்சல் அனுப்ப முடியவில்லை. Brevo அமைப்பைச் சரிபார்க்கவும்.")
    return render_template("auth.html", mode="verify", lang=lang, t=TEXT[lang],
                           error=error, user=None, email=user.email)


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    lang = get_lang(request.form if request.method == "POST" else request.args)
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        user = User.query.filter_by(email=email).first()
        # Generic response: never reveal whether an email is registered.
        session["reset_user_id"] = user.id if user else 0
        session["reset_email"] = email
        if user:
            try:
                create_and_send_otp(user, purpose="reset")
            except Exception:
                app.logger.exception("Password reset OTP email failed")
        return redirect(url_for("reset_password", lang=lang))
    return render_template("auth.html", mode="forgot", lang=lang, t=TEXT[lang],
                           error=None, success=None, user=None, email="")


@app.route("/reset-password", methods=["GET", "POST"])
def reset_password():
    lang = get_lang(request.form if request.method == "POST" else request.args)
    if "reset_email" not in session:
        return redirect(url_for("forgot_password", lang=lang))
    user = db.session.get(User, session.get("reset_user_id") or 0)
    email = session.get("reset_email", "")
    error = None
    if request.method == "POST":
        code = re.sub(r"\D", "", request.form.get("otp") or "")
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""
        record = None
        if user:
            record = (OtpCode.query.filter_by(
                user_id=user.id, purpose="reset", used=False)
                .order_by(OtpCode.created_at.desc()).first())
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if len(password) < 6 or password != confirm:
            error = ("New password must be at least 6 characters and both passwords must match."
                     if lang == "en" else
                     "புதிய கடவுச்சொல் குறைந்தது 6 எழுத்துகள் இருக்க வேண்டும்; இரண்டும் ஒன்றாக இருக்க வேண்டும்.")
        elif not record or record.expires_at < now:
            error = ("OTP expired or invalid. Please request a new OTP."
                     if lang == "en" else
                     "OTP காலாவதியானது அல்லது தவறானது. புதிய OTP கேளுங்கள்.")
        elif record.attempts >= 5:
            record.used = True
            db.session.commit()
            error = ("Too many wrong attempts. Please request a new OTP."
                     if lang == "en" else
                     "பல தவறான முயற்சிகள். புதிய OTP கேளுங்கள்.")
        elif len(code) != 4 or not check_password_hash(record.code_hash, code):
            record.attempts += 1
            db.session.commit()
            error = ("Wrong OTP. Please check your email and try again."
                     if lang == "en" else
                     "தவறான OTP. மின்னஞ்சலைச் சரிபார்த்து மீண்டும் முயற்சிக்கவும்.")
        else:
            record.used = True
            user.password_hash = generate_password_hash(password)
            # Receiving the email OTP also proves ownership of the email.
            user.is_verified = True
            db.session.commit()
            session.pop("reset_user_id", None)
            session.pop("reset_email", None)
            session.pop("pending_user_id", None)
            return render_template(
                "auth.html", mode="login", lang=lang, t=TEXT[lang], error=None,
                success=TEXT[lang]["reset_success"], user=None, email=user.email)
    return render_template("auth.html", mode="reset", lang=lang, t=TEXT[lang],
                           error=error, success=None, user=None, email=email)


@app.route("/resend-reset-otp", methods=["POST"])
def resend_reset_otp():
    lang = get_lang(request.form)
    if "reset_email" not in session:
        return redirect(url_for("forgot_password", lang=lang))
    user = db.session.get(User, session.get("reset_user_id") or 0)
    if user:
        try:
            create_and_send_otp(user, purpose="reset")
        except Exception:
            app.logger.exception("Password reset OTP resend failed")
    return redirect(url_for("reset_password", lang=lang))


@app.route("/login", methods=["GET", "POST"])
def login():
    lang = get_lang(request.form if request.method == "POST" else request.args)
    error = None
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password) and not user.is_verified:
            session["pending_user_id"] = user.id
            try:
                create_and_send_otp(user)
            except Exception:
                app.logger.exception("OTP email failed on login")
            return redirect(url_for("verify_otp", lang=lang))
        if user and check_password_hash(user.password_hash, password):
            session["user_id"] = user.id
            nxt = request.args.get("next") or ""
            if nxt.startswith("/") and not nxt.startswith("//"):
                return redirect(nxt)
            return redirect(url_for("home", lang=lang))
        error = ("Wrong email or password." if lang == "en"
                 else "மின்னஞ்சல் அல்லது கடவுச்சொல் தவறு.")
    return render_template("auth.html", mode="login", lang=lang, t=TEXT[lang],
                           error=error, user=None, email="")


@app.route("/logout")
def logout():
    lang = get_lang(request.args)
    session.pop("user_id", None)
    return redirect(url_for("login", lang=lang))


@app.route("/")
@login_required
def home():
    return render_home(get_lang(request.args))


@app.route("/history")
@login_required
def history():
    lang = get_lang(request.args)
    rows = (Prediction.query.filter_by(user_id=session["user_id"])
            .order_by(Prediction.created_at.desc()).limit(50).all())
    return render_template("history.html", rows=rows, lang=lang, t=TEXT[lang],
                           user=current_user())


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    lang = get_lang(request.form)
    values, errors = parse_inputs(request.form, lang)
    if errors:
        return render_home(lang, error=" ".join(errors), form_values=request.form)
    result = predict_result(values, lang)
    db.session.add(Prediction(
        user_id=session["user_id"], n=values["N"], p=values["P"], k=values["K"],
        temperature=values["temperature"], humidity=values["humidity"],
        ph=values["ph"], rainfall=values["rainfall"],
        best_crop=result["best_crop"], best_confidence=result["best"]["confidence"],
        top3_json=json.dumps(result["top3"], ensure_ascii=False)))
    db.session.commit()
    return render_home(lang, result=result, form_values=request.form)


@app.route("/download-pdf", methods=["POST"])
@login_required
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
