"""
AI-Based Crop Recommendation System Using Machine Learning
Flask Web Application - v12 (Leaf disease check + Market price + Tamil voice)
Features: Register (name/mobile/email/4-digit PIN, no OTP, direct login),
Login (mobile + PIN), Forgot-PIN email OTP via Brevo/Logout,
per-user History, permanent database
(Neon PostgreSQL via DATABASE_URL, SQLite fallback locally),
Tamil/English toggle, crop details card, PDF report download,
Top-3 recommendations with confidence, NPK fertilizer suggestion.
Run local: python app.py  |  Render: gunicorn app:app (PORT env)
Demo account (panel demo): mobile 9876543210 / PIN 1234
"""
import base64
import colorsys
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

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # soil photo max 8 MB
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
            db.session.add(User(name="Demo Farmer", email="demo@demo.com", mobile="9876543210",
                                is_verified=True,
                                password_hash=generate_password_hash("1234")))
        else:
            # Migrate old demo (email/password) to mobile + 4-digit PIN.
            demo.is_verified = True
            owner = User.query.filter_by(mobile="9876543210").first()
            if not owner or owner.id == demo.id:
                demo.mobile = "9876543210"
            demo.password_hash = generate_password_hash("1234")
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
    subject = ("Reset your Crop Recommendation PIN" if is_reset
               else "Your Crop Recommendation OTP")
    action = "PIN reset OTP" if is_reset else "email verification OTP"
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
        "name": "Full Name", "email": "Email", "password": "4-digit PIN", "pin": "4-digit PIN",
        "login_title": "🔐 Farmer Login", "register_title": "📝 Create Account",
        "no_account": "New user?", "have_account": "Already have an account?",
        "demo_hint": "Panel demo: Mobile 9876543210 / PIN 1234",
        "mobile": "Mobile Number (10-digit)", "otp": "Email OTP (4-digit)",
        "verify_title": "✉️ Verify Email OTP", "verify": "Verify OTP",
        "resend": "Resend OTP", "otp_sent": "OTP sent to your email. It is valid for 10 minutes.",
        "forgot": "Forgot PIN?", "forgot_title": "🔑 Forgot PIN",
        "forgot_hint": "Enter your registered email. We will send a 4-digit OTP to reset your PIN.",
        "send_reset_otp": "Send Reset OTP", "reset_title": "🔐 Reset PIN",
        "reset_hint": "If this email is registered, a 4-digit OTP has been sent. It is valid for 10 minutes.",
        "new_password": "New 4-digit PIN", "confirm_password": "Confirm New PIN",
        "reset_password": "Reset PIN", "back_login": "Back to Login",
        "reset_success": "PIN changed successfully. Please login with your mobile number and new PIN.",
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
        "name": "முழு பெயர்", "email": "மின்னஞ்சல்", "password": "4 இலக்க PIN", "pin": "4 இலக்க PIN",
        "login_title": "🔐 விவசாயி உள்நுழைவு", "register_title": "📝 கணக்கை உருவாக்கு",
        "no_account": "புதிய பயனரா?", "have_account": "ஏற்கனவே கணக்கு உள்ளதா?",
        "demo_hint": "Panel demo: Mobile 9876543210 / PIN 1234",
        "mobile": "கைபேசி எண் (10 இலக்கம்)", "otp": "மின்னஞ்சல் OTP (4 இலக்கம்)",
        "verify_title": "✉️ மின்னஞ்சல் OTP சரிபார்ப்பு", "verify": "OTP சரிபார்",
        "resend": "OTP மீண்டும் அனுப்பு", "otp_sent": "OTP உங்கள் மின்னஞ்சலுக்கு அனுப்பப்பட்டது. 10 நிமிடங்கள் செல்லுபடியாகும்.",
        "forgot": "PIN மறந்துவிட்டீர்களா?", "forgot_title": "🔑 PIN மறந்துவிட்டீர்களா?",
        "forgot_hint": "பதிவு செய்த மின்னஞ்சலை உள்ளிடுங்கள். PIN-ஐ மாற்ற 4 இலக்க OTP அனுப்புவோம்.",
        "send_reset_otp": "Reset OTP அனுப்பு", "reset_title": "🔐 புதிய PIN அமை",
        "reset_hint": "இந்த மின்னஞ்சல் பதிவு செய்யப்பட்டிருந்தால், 4 இலக்க OTP அனுப்பப்பட்டுள்ளது. 10 நிமிடங்கள் செல்லுபடியாகும்.",
        "new_password": "புதிய 4 இலக்க PIN", "confirm_password": "புதிய PIN-ஐ மீண்டும் உள்ளிடுங்கள்",
        "reset_password": "PIN-ஐ மாற்று", "back_login": "Login பக்கத்திற்குத் திரும்பு",
        "reset_success": "PIN வெற்றிகரமாக மாற்றப்பட்டது. கைபேசி எண் + புதிய PIN உடன் உள்நுழையுங்கள்.",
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
            "market": MARKET_PRICES.get(key),
        })
    return {
        "top3": top3,
        "best_crop": top3[0]["crop"],
        "best": top3[0],
        "fertilizer": fertilizer_suggestion(values["N"], values["P"], values["K"], lang),
        "fertilizer_qty": fertilizer_quantity(top3[0]["key"], values["N"], values["P"], values["K"]),
        "market": MARKET_PRICES.get(top3[0]["key"]),
        "inputs": values,
    }


# ---------- Weather auto-fill (v11, Open-Meteo free API, no key) ----------
TN_DISTRICTS = [
    ("Ariyalur", 11.14, 79.08),
    ("Chengalpattu", 12.69, 79.98),
    ("Chennai", 13.08, 80.27),
    ("Coimbatore", 11.02, 76.96),
    ("Cuddalore", 11.75, 79.77),
    ("Dharmapuri", 12.13, 78.16),
    ("Dindigul", 10.37, 77.98),
    ("Erode", 11.34, 77.72),
    ("Kallakurichi", 11.74, 78.96),
    ("Kanchipuram", 12.83, 79.70),
    ("Kanyakumari", 8.09, 77.54),
    ("Karur", 10.96, 78.08),
    ("Krishnagiri", 12.52, 78.21),
    ("Madurai", 9.93, 78.12),
    ("Mayiladuthurai", 11.10, 79.65),
    ("Nagapattinam", 10.77, 79.84),
    ("Namakkal", 11.22, 78.17),
    ("Nilgiris (Ooty)", 11.41, 76.69),
    ("Perambalur", 11.23, 78.88),
    ("Pudukkottai", 10.38, 78.82),
    ("Ramanathapuram", 9.36, 78.83),
    ("Ranipet", 12.92, 79.33),
    ("Salem", 11.66, 78.15),
    ("Sivaganga", 9.84, 78.48),
    ("Tenkasi", 8.96, 77.32),
    ("Thanjavur", 10.79, 79.14),
    ("Theni", 10.01, 77.48),
    ("Thoothukudi", 8.76, 78.13),
    ("Tiruchirappalli", 10.79, 78.70),
    ("Tirunelveli", 8.71, 77.76),
    ("Tirupathur", 12.50, 78.57),
    ("Tiruppur", 11.11, 77.34),
    ("Tiruvallur", 13.14, 79.91),
    ("Tiruvannamalai", 12.23, 79.07),
    ("Tiruvarur", 10.77, 79.63),
    ("Vellore", 12.92, 79.13),
    ("Villupuram", 11.94, 79.49),
    ("Virudhunagar", 9.58, 77.96),
]


def _weather_get_json(url, timeout=8):
    req = urllib.request.Request(url, headers={
        "User-Agent": "SmartCropAI/1.0 (student crop recommendation project)",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# Tamil Nadu average monthly rainfall (mm) - only used as an estimate when
# the live rainfall source is rate-limited/unavailable.
TN_MONTH_RAIN_MM = {1: 20, 2: 20, 3: 35, 4: 50, 5: 90, 6: 60,
                    7: 90, 8: 110, 9: 110, 10: 180, 11: 180, 12: 90}


def fetch_weather(lat, lon):
    """Current temp/humidity + rainfall estimate, multi-source.

    1) Open-Meteo (best: real last-30-days rainfall). It rate-limits
       shared IPs (HTTP 429 seen live on Render), so on any failure:
    2) MET Norway locationforecast (temp/humidity) + TN monthly-normal
       rainfall estimate, then
    3) wttr.in as a final fallback.
    Raises only if every source fails.
    """
    errors = []
    # --- Source 1: Open-Meteo ---
    try:
        url = ("https://api.open-meteo.com/v1/forecast"
               f"?latitude={lat}&longitude={lon}"
               "&current=temperature_2m,relative_humidity_2m"
               "&daily=precipitation_sum&past_days=30&forecast_days=1"
               "&timezone=Asia%2FKolkata")
        data = _weather_get_json(url, timeout=8)
        current = data.get("current") or {}
        temp = current.get("temperature_2m")
        humidity = current.get("relative_humidity_2m")
        daily = (data.get("daily") or {}).get("precipitation_sum") or []
        rainfall_30d = round(sum(v for v in daily if isinstance(v, (int, float))), 1)
        if temp is None or humidity is None:
            raise ValueError("open-meteo incomplete")
        return {"temperature": round(float(temp), 1),
                "humidity": round(float(humidity)),
                "rainfall": max(0, min(400, rainfall_30d)),
                "source": "Open-Meteo"}
    except Exception as exc:  # 429 rate-limit, timeout, etc.
        errors.append(f"open-meteo: {type(exc).__name__} {exc}")
    rainfall_est = TN_MONTH_RAIN_MM.get(datetime.now().month, 80)
    # --- Source 2: MET Norway ---
    try:
        url = ("https://api.met.no/weatherapi/locationforecast/2.0/compact"
               f"?lat={float(lat):.4f}&lon={float(lon):.4f}")
        data = _weather_get_json(url, timeout=8)
        details = data["properties"]["timeseries"][0]["data"]["instant"]["details"]
        temp = details.get("air_temperature")
        humidity = details.get("relative_humidity")
        if temp is None or humidity is None:
            raise ValueError("met.no incomplete")
        print("weather fallback met.no; open-meteo failed:", errors, flush=True)
        return {"temperature": round(float(temp), 1),
                "humidity": round(float(humidity)),
                "rainfall": rainfall_est,
                "source": "MET Norway"}
    except Exception as exc:
        errors.append(f"met.no: {type(exc).__name__} {exc}")
    # --- Source 3: wttr.in ---
    try:
        data = _weather_get_json(f"https://wttr.in/{lat},{lon}?format=j1", timeout=8)
        cur = data["current_condition"][0]
        print("weather fallback wttr.in; earlier failed:", errors, flush=True)
        return {"temperature": round(float(cur["temp_C"]), 1),
                "humidity": round(float(cur["humidity"])),
                "rainfall": rainfall_est,
                "source": "wttr.in"}
    except Exception as exc:
        errors.append(f"wttr.in: {type(exc).__name__} {exc}")
    print("weather all sources failed:", errors, flush=True)
    raise RuntimeError("all weather sources failed: " + "; ".join(errors))


# ---------- Fertilizer quantity per acre (v11) ----------
# Typical recommended N-P-K dose (kg/ha) per crop, general advisory ranges.
CROP_NPK_NEED = {
    "rice": (120, 60, 60), "maize": (150, 75, 75), "chickpea": (25, 50, 25),
    "kidneybeans": (60, 60, 60), "pigeonpeas": (25, 50, 25),
    "mothbeans": (20, 40, 20), "mungbean": (25, 50, 25),
    "blackgram": (25, 50, 25), "lentil": (20, 40, 20),
    "pomegranate": (120, 60, 60), "banana": (200, 60, 200),
    "mango": (100, 50, 100), "grapes": (150, 75, 150),
    "watermelon": (100, 50, 50), "muskmelon": (80, 40, 40),
    "apple": (100, 50, 100), "orange": (120, 60, 60),
    "papaya": (150, 75, 75), "coconut": (100, 50, 100),
    "cotton": (120, 60, 60), "jute": (80, 40, 40), "coffee": (120, 60, 120),
}


def fertilizer_quantity(crop_key, n, p, k):
    """Per-acre Urea/DAP/MOP estimate from crop need minus soil NPK.

    DAP supplies P (46% P2O5) plus some N (18%); Urea (46% N) covers the
    remaining N; MOP (60% K2O) covers K. 1 ha = 2.471 acre.
    """
    need_n, need_p, need_k = CROP_NPK_NEED.get(crop_key, (100, 50, 50))
    def_n = max(0.0, need_n - n)
    def_p = max(0.0, need_p - p)
    def_k = max(0.0, need_k - k)
    dap_ha = def_p / 0.46 if def_p else 0.0
    urea_ha = max(0.0, def_n - dap_ha * 0.18) / 0.46 if def_n else 0.0
    mop_ha = def_k / 0.60 if def_k else 0.0
    per_acre = lambda kg_ha: round(kg_ha * 0.4047)
    return {
        "need": {"N": need_n, "P": need_p, "K": need_k},
        "urea": per_acre(urea_ha), "dap": per_acre(dap_ha),
        "mop": per_acre(mop_ha),
    }


# ---------- Soil Photo Analysis (v9) + NPK estimate (v10) ----------
def analyze_soil_photo(file_bytes, lang="en"):
    """Estimate soil type/moisture from photo colours (Pillow + numpy).

    Honest scope: colour-based estimate only. Exact N/P/K/pH cannot be
    measured from a photo; that needs a soil sensor or lab test.
    """
    from PIL import Image
    img = Image.open(io.BytesIO(file_bytes))
    img.verify()  # raises on invalid/corrupt image
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    # small preview for the result card
    preview = img.copy()
    preview.thumbnail((480, 480))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=80)
    preview_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    small = img.resize((160, 160))
    arr = np.asarray(small, dtype=float) / 255.0
    r, g, b = [float(arr[:, :, i].mean()) for i in range(3)]
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)  # val = brightness
    gray = arr.mean(axis=2)
    texture_score = float(np.abs(np.gradient(gray)[0]).mean() +
                          np.abs(np.gradient(gray)[1]).mean())

    # --- soil type estimate from colour ---
    if val < 0.24 and sat < 0.40:
        soil_en, soil_ta, emoji = "Black Cotton Soil", "கரிசல் மண்", "⬛"
        note_en = "Dark colour suggests black cotton soil, good moisture holding."
        note_ta = "கருமை நிறம் கரிசல் மண்ணை குறிக்கிறது, ஈரப்பதம் நன்றாக தங்கும்."
    elif (hue < 0.09 or hue > 0.94) and sat > 0.58 and r > g > b:
        soil_en, soil_ta, emoji = "Red Soil", "செம்மண்", "🟥"
        note_en = "Reddish colour suggests red soil, iron-rich and well drained."
        note_ta = "சிவப்பு நிறம் செம்மண்ணை குறிக்கிறது, இரும்பு சத்து அதிகம், நீர் வடிகால் நல்லது."
    elif val > 0.52 and sat < 0.48:
        soil_en, soil_ta, emoji = "Sandy Soil", "மணல் மண்", "🟨"
        note_en = "Light colour suggests sandy soil, drains fast, needs more organic manure."
        note_ta = "வெளிர் நிறம் மணல் மண்ணை குறிக்கிறது, நீர் வேகமாக வடியும், இயற்கை உரம் அதிகம் தேவை."
    else:
        soil_en, soil_ta, emoji = "Loamy Soil", "வண்டல் மண்", "🟫"
        note_en = "Balanced brown colour suggests loamy soil, generally good for most crops."
        note_ta = "பழுப்பு நிறம் வண்டல் மண்ணை குறிக்கிறது, பெரும்பாலான பயிர்களுக்கு ஏற்றது."

    # --- moisture estimate from darkness ---
    if val < 0.26:
        moist_en, moist_ta = "Wet / High moisture", "ஈரம் அதிகம்"
    elif val < 0.46:
        moist_en, moist_ta = "Moderate moisture", "நடுத்தர ஈரம்"
    else:
        moist_en, moist_ta = "Dry / Low moisture", "ஈரம் குறைவு"

    # --- texture note from image roughness ---
    if texture_score > 0.055:
        tex_en, tex_ta = "Coarse / rough texture (stones or clumps visible)", "கரடுமுரடான தன்மை"
    elif texture_score > 0.028:
        tex_en, tex_ta = "Medium texture", "நடுத்தர தன்மை"
    else:
        tex_en, tex_ta = "Fine / smooth texture", "மென்மையான தன்மை"

    # --- N/P/K/pH estimate ranges by soil type (rule-based, v10) ---
    # Typical ranges for each soil type; photo colour cannot measure
    # nutrients exactly, so these are estimates only.
    npk_ranges = {
        "Red Soil":          {"N": (50, 80),  "P": (20, 40), "K": (30, 50), "ph": (5.5, 6.5)},
        "Black Cotton Soil": {"N": (80, 120), "P": (30, 50), "K": (50, 80), "ph": (7.0, 8.0)},
        "Sandy Soil":        {"N": (20, 40),  "P": (10, 25), "K": (20, 35), "ph": (6.0, 7.0)},
        "Loamy Soil":        {"N": (70, 100), "P": (35, 55), "K": (40, 60), "ph": (6.0, 7.0)},
    }
    ranges = npk_ranges[soil_en]
    # darker/wetter soil usually holds more nitrogen; very dry/light less
    n_adj = 5 if val < 0.26 else (-5 if val > 0.52 else 0)
    estimates = {}
    for key, (lo, hi) in ranges.items():
        mid = (lo + hi) / 2
        if key == "N":
            mid = min(hi, max(lo, mid + n_adj))
        estimates[key] = {"low": lo, "high": hi,
                          "mid": round(mid, 1) if key == "ph" else int(round(mid))}

    ta = (lang == "ta")
    return {
        "preview": preview_uri,
        "emoji": emoji,
        "soil_type": soil_ta if ta else soil_en,
        "soil_type_en": soil_en,
        "moisture": moist_ta if ta else moist_en,
        "texture": tex_ta if ta else tex_en,
        "note": note_ta if ta else note_en,
        "rgb": tuple(int(round(c * 255)) for c in (r, g, b)),
        "brightness": round(val * 100),
        "saturation": round(sat * 100),
        "estimates": estimates,
    }


@app.errorhandler(413)
def too_large(_e):
    return render_home("en", soil_error="Photo too large. Maximum 8 MB photo upload pannunga."), 413


@app.route("/soil-photo", methods=["POST"])
@login_required
def soil_photo():
    lang = get_lang(request.form)
    upload = request.files.get("soil_photo")
    if upload is None or not upload.filename:
        msg = ("Soil photo select pannunga." if lang == "en"
               else "மண் புகைப்படத்தை தேர்வு செய்யுங்கள்.")
        return render_home(lang, soil_error=msg)
    allowed = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    if not upload.filename.lower().endswith(allowed):
        msg = ("JPG / PNG photo mattum upload pannunga." if lang == "en"
               else "JPG / PNG புகைப்படம் மட்டும் பதிவேற்றுங்கள்.")
        return render_home(lang, soil_error=msg)
    data = upload.read()
    if len(data) > 8 * 1024 * 1024:
        return render_home(lang, soil_error="Photo too large. Maximum 8 MB.")
    try:
        soil = analyze_soil_photo(data, lang)
    except Exception:
        msg = ("Indha photo read panna mudiyala. Vera clear soil photo try pannunga."
               if lang == "en" else
               "இந்த புகைப்படத்தை படிக்க முடியவில்லை. வேறு தெளிவான மண் புகைப்படம் முயற்சிக்கவும்.")
        return render_home(lang, soil_error=msg)
    autofill = {"N": soil["estimates"]["N"]["mid"],
                "P": soil["estimates"]["P"]["mid"],
                "K": soil["estimates"]["K"]["mid"],
                "ph": soil["estimates"]["ph"]["mid"]}
    return render_home(lang, soil=soil, form_values=autofill)


# ---------- Indicative market prices (v12) ----------
# Approximate Rs/quintal ranges for guidance only. Actual mandi price
# changes daily by district/quality; check local mandi / eNAM for today.
MARKET_PRICES = {
    "rice": (2200, 2400), "maize": (2100, 2400), "chickpea": (5200, 5800),
    "kidneybeans": (8000, 10000), "pigeonpeas": (7000, 8000),
    "mothbeans": (5500, 6500), "mungbean": (8000, 8800),
    "blackgram": (7000, 7800), "lentil": (6000, 6800),
    "pomegranate": (8000, 12000), "banana": (1500, 2500),
    "mango": (4000, 8000), "grapes": (6000, 10000),
    "watermelon": (800, 1500), "muskmelon": (1500, 2500),
    "apple": (8000, 14000), "orange": (3000, 5000),
    "papaya": (1500, 2500), "coconut": (2500, 3500),
    "cotton": (7000, 8000), "jute": (5000, 6000), "coffee": (18000, 25000),
}


def market_price_list():
    out = []
    for key, (emoji, tamil, *_rest) in CROP_DETAILS.items():
        low, high = MARKET_PRICES.get(key, (0, 0))
        out.append({"key": key, "crop": key.title(), "emoji": emoji,
                    "tamil": tamil, "low": low, "high": high})
    return out


# ---------- Leaf disease photo check (v12) ----------
def analyze_leaf_photo(file_bytes, lang="en"):
    """Colour-ratio leaf health estimate (Pillow + numpy).

    Green / yellow / brown-spot pixel ratios -> healthy, possible nutrient
    deficiency yellowing, or possible fungal spots. Estimate only: real
    disease diagnosis needs field inspection by an agriculture officer.
    """
    from PIL import Image
    img = Image.open(io.BytesIO(file_bytes))
    img.verify()
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    preview = img.copy(); preview.thumbnail((480, 480))
    buf = io.BytesIO(); preview.save(buf, format="JPEG", quality=80)
    preview_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    arr = np.asarray(img.resize((200, 200)), dtype=float)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    green = (g > r + 15) & (g > b + 10) & (g > 60)
    yellow = (r > 120) & (g > 100) & (b < 130) & (np.abs(r - g) < 70)
    brown = (r > 50) & (r < 190) & (g < r * 0.78) & (b < g + 10) & ~yellow
    total = float(arr.shape[0] * arr.shape[1])
    gp, yp, bp = [round(float(m.sum()) / total * 100, 1) for m in (green, yellow, brown)]

    if bp >= 12 or (bp >= 8 and gp < 60):
        key, emoji = "spots", "🟤"
        title_en, title_ta = "Possible fungal / leaf spots", "பூஞ்சை / இலைப் புள்ளி நோய் இருக்கலாம்"
        advice_en = ("Brown/dark spots are high. Remove badly affected leaves, avoid wetting "
                     "leaves while watering, and show the plant to an agriculture officer "
                     "before spraying any fungicide.")
        advice_ta = ("பழுப்பு/கரும் புள்ளிகள் அதிகம். பாதிக்கப்பட்ட இலைகளை அகற்றுங்கள், "
                     "இலைகளில் நீர் படாமல் பாசனம் செய்யுங்கள். மருந்து அடிக்கும் முன் "
                     "வேளாண் அலுவலரிடம் செடியை காட்டுங்கள்.")
    elif yp >= 25:
        key, emoji = "yellow", "🟡"
        title_en, title_ta = "Possible nutrient deficiency (yellowing)", "சத்து குறைபாடு இருக்கலாம் (மஞ்சள் நிறம்)"
        advice_en = ("Yellowing is high; nitrogen or iron deficiency is possible. Check soil "
                     "test values, drainage and watering before adding fertilizer.")
        advice_ta = ("மஞ்சள் நிறம் அதிகம்; நைட்ரஜன் அல்லது இரும்பு சத்து குறைபாடு இருக்கலாம். "
                     "உரம் இடும் முன் மண் பரிசோதனை, வடிகால், பாசனத்தை சரிபாருங்கள்.")
    elif gp >= 55 and bp < 8 and yp < 25:
        key, emoji = "healthy", "🟢"
        title_en, title_ta = "Leaf looks healthy", "இலை ஆரோக்கியமாக தெரிகிறது"
        advice_en = "Green colour is dominant. Continue regular watering and field monitoring."
        advice_ta = "பச்சை நிறம் அதிகம். வழக்கமான பாசனமும் கண்காணிப்பும் தொடருங்கள்."
    elif yp >= 12:
        key, emoji = "mild_yellow", "🟡"
        title_en, title_ta = "Mild yellowing — watch closely", "லேசான மஞ்சள் — கவனமாக கண்காணியுங்கள்"
        advice_en = "Some yellowing seen. Watch new leaves for a few days and check watering/fertilizer."
        advice_ta = "சிறிது மஞ்சள் தெரிகிறது. சில நாட்கள் புதிய இலைகளை கவனியுங்கள்; பாசனம்/உரத்தை சரிபாருங்கள்."
    elif bp >= 5:
        key, emoji = "mild_spots", "🟤"
        title_en, title_ta = "Some spots — watch closely", "சிறிது புள்ளிகள் — கவனமாக கண்காணியுங்கள்"
        advice_en = "A few brown spots seen. Monitor daily; if spots spread, consult an agriculture officer."
        advice_ta = "சில பழுப்பு புள்ளிகள் தெரிகிறது. தினமும் கவனியுங்கள்; பரவினால் வேளாண் அலுவலரை அணுகுங்கள்."
    else:
        key, emoji = "unclear", "❓"
        title_en, title_ta = "Not clear from this photo", "இந்த புகைப்படத்தில் தெளிவாக தெரியவில்லை"
        advice_en = "Take a close, clear photo of one leaf in daylight, filling most of the frame."
        advice_ta = "பகல் வெளிச்சத்தில் ஒரு இலையை நெருக்கமாக, தெளிவாக புகைப்படம் எடுங்கள்."
    ta = (lang == "ta")
    return {"preview": preview_uri, "emoji": emoji, "status": key,
            "title": title_ta if ta else title_en,
            "advice": advice_ta if ta else advice_en,
            "green_pct": gp, "yellow_pct": yp, "brown_pct": bp}


@app.route("/leaf-photo", methods=["POST"])
@login_required
def leaf_photo():
    lang = get_lang(request.form)
    upload = request.files.get("leaf_photo")
    if upload is None or not upload.filename:
        msg = ("Leaf photo select pannunga." if lang == "en"
               else "இலை புகைப்படத்தை தேர்வு செய்யுங்கள்.")
        return render_home(lang, leaf_error=msg)
    if not upload.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
        msg = ("JPG / PNG photo mattum upload pannunga." if lang == "en"
               else "JPG / PNG புகைப்படம் மட்டும் பதிவேற்றுங்கள்.")
        return render_home(lang, leaf_error=msg)
    data = upload.read()
    if len(data) > 8 * 1024 * 1024:
        return render_home(lang, leaf_error="Photo too large. Maximum 8 MB.")
    try:
        leaf = analyze_leaf_photo(data, lang)
    except Exception:
        msg = ("Indha photo read panna mudiyala. Vera clear leaf photo try pannunga."
               if lang == "en" else
               "இந்த புகைப்படத்தை படிக்க முடியவில்லை. வேறு தெளிவான இலை புகைப்படம் முயற்சிக்கவும்.")
        return render_home(lang, leaf_error=msg)
    return render_home(lang, leaf=leaf)


def render_home(lang, result=None, error=None, form_values=None, soil=None, soil_error=None,
                weather=None, weather_error=None, leaf=None, leaf_error=None):
    return render_template("index.html", fields=FIELDS, result=result, error=error,
                           form_values=form_values or {}, soil=soil, soil_error=soil_error,
                           weather=weather, weather_error=weather_error,
                           leaf=leaf, leaf_error=leaf_error,
                           market_prices=market_price_list(),
                           districts=TN_DISTRICTS,
                           lang=lang, t=TEXT[lang],
                           user=current_user())



@app.route("/weather", methods=["POST"])
@login_required
def weather_autofill():
    lang = get_lang(request.form)
    # Preserve any NPK/pH values already in the form (e.g. soil-photo autofill)
    preserved = {f: request.form.get("keep_" + f, "") for f in ("N", "P", "K", "ph")}
    preserved = {k: v for k, v in preserved.items() if v not in ("", None)}
    district = (request.form.get("district") or "").strip()
    lat = lon = None
    place = district
    for name, dlat, dlon in TN_DISTRICTS:
        if name == district:
            lat, lon = dlat, dlon
            break
    if lat is None:
        try:
            lat = float(request.form.get("lat") or "")
            lon = float(request.form.get("lon") or "")
            place = "Your location" if lang == "en" else "உங்கள் இடம்"
        except ValueError:
            lat = lon = None
    if lat is None:
        msg = ("District select pannunga, illa location button use pannunga."
               if lang == "en" else
               "மாவட்டத்தை தேர்வு செய்யுங்கள் அல்லது இருப்பிட பொத்தானை பயன்படுத்துங்கள்.")
        return render_home(lang, weather_error=msg, form_values=preserved)
    try:
        w = fetch_weather(lat, lon)
    except Exception:
        msg = ("Weather data ippo kidaikala. Temperature, humidity, rainfall manual-aa enter pannunga."
               if lang == "en" else
               "வானிலை தகவல் இப்போது கிடைக்கவில்லை. வெப்பநிலை, ஈரப்பதம், மழை அளவை கையால் உள்ளிடுங்கள்.")
        return render_home(lang, weather_error=msg, form_values=preserved)
    w["place"] = place
    form_values = dict(preserved)
    form_values.update({"temperature": w["temperature"],
                        "humidity": w["humidity"], "rainfall": w["rainfall"]})
    return render_home(lang, weather=w, form_values=form_values)


@app.route("/register", methods=["GET", "POST"])
def register():
    lang = get_lang(request.form if request.method == "POST" else request.args)
    error = None
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        mobile = normalize_mobile(request.form.get("mobile"))
        email = (request.form.get("email") or "").strip().lower()
        pin = re.sub(r"\D", "", request.form.get("pin") or request.form.get("password") or "")
        existing_email = User.query.filter_by(email=email).first() if email else None
        existing_mobile = User.query.filter_by(mobile=mobile).first() if mobile else None
        reclaim = (existing_email if existing_email and not existing_email.is_verified
                   and (not existing_mobile or existing_mobile.id == existing_email.id)
                   else None)
        if not name or "@" not in email:
            error = ("Name and correct email required." if lang == "en" else
                     "பெயர் மற்றும் சரியான மின்னஞ்சல் தேவை.")
        elif not MOBILE_RE.match(mobile):
            error = ("Enter a valid 10-digit Indian mobile number starting with 6-9."
                     if lang == "en" else
                     "6-9 இல் தொடங்கும் சரியான 10 இலக்க இந்திய கைபேசி எண்ணை உள்ளிடுங்கள்.")
        elif not re.fullmatch(r"\d{4}", pin):
            error = ("PIN must be exactly 4 digits." if lang == "en" else
                     "PIN சரியாக 4 இலக்கங்கள் இருக்க வேண்டும்.")
        elif existing_email and not reclaim:
            error = ("This email is already registered. Please login." if lang == "en"
                     else "இந்த மின்னஞ்சல் ஏற்கனவே பதிவு செய்யப்பட்டுள்ளது. உள்நுழையுங்கள்.")
        elif existing_mobile and not reclaim:
            error = ("This mobile number is already registered. Please login." if lang == "en"
                     else "இந்த கைபேசி எண் ஏற்கனவே பதிவு செய்யப்பட்டுள்ளது. உள்நுழையுங்கள்.")
        else:
            user = reclaim or User(email=email)
            user.name, user.mobile, user.is_verified = name, mobile, True
            user.password_hash = generate_password_hash(pin)
            db.session.add(user)
            db.session.commit()
            session["user_id"] = user.id
            session.pop("pending_user_id", None)
            return redirect(url_for("home", lang=lang))
    return render_template("auth.html", mode="register", lang=lang, t=TEXT[lang],
                           error=error, user=None, email="")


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
                app.logger.exception("PIN reset OTP email failed")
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
        password = re.sub(r"\D", "", request.form.get("pin") or request.form.get("password") or "")
        confirm = re.sub(r"\D", "", request.form.get("confirm_pin") or request.form.get("confirm_password") or "")
        record = None
        if user:
            record = (OtpCode.query.filter_by(
                user_id=user.id, purpose="reset", used=False)
                .order_by(OtpCode.created_at.desc()).first())
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if not re.fullmatch(r"\d{4}", password) or password != confirm:
            error = ("New PIN must be exactly 4 digits and both PINs must match."
                     if lang == "en" else
                     "புதிய PIN சரியாக 4 இலக்கங்கள் இருக்க வேண்டும்; இரண்டும் ஒன்றாக இருக்க வேண்டும்.")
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
            app.logger.exception("PIN reset OTP resend failed")
    return redirect(url_for("reset_password", lang=lang))


@app.route("/login", methods=["GET", "POST"])
def login():
    lang = get_lang(request.form if request.method == "POST" else request.args)
    error = None
    if request.method == "POST":
        mobile = normalize_mobile(request.form.get("mobile"))
        pin = re.sub(r"\D", "", request.form.get("pin") or request.form.get("password") or "")
        user = User.query.filter_by(mobile=mobile).first() if mobile else None
        if user and re.fullmatch(r"\d{4}", pin) and check_password_hash(user.password_hash, pin):
            user.is_verified = True
            db.session.commit()
            session["user_id"] = user.id
            nxt = request.args.get("next") or ""
            if nxt.startswith("/") and not nxt.startswith("//"):
                return redirect(nxt)
            return redirect(url_for("home", lang=lang))
        error = ("Wrong mobile number or PIN." if lang == "en"
                 else "கைபேசி எண் அல்லது PIN தவறு.")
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
