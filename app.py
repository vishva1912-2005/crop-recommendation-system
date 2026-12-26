"""
AI-Based Crop Recommendation System Using Machine Learning
Flask Web Application - v20 (Crop Monitor: sowing date -> water/fertilizer/check/harvest alerts)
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
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from functools import wraps

import joblib
import numpy as np
from flask import (Flask, Response, flash, redirect, render_template, request,
                   send_file, send_from_directory, session, url_for)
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
    expenses = db.relationship("Expense", backref="user", lazy=True,
                               cascade="all, delete-orphan")
    crop_monitors = db.relationship("CropMonitor", backref="user", lazy=True,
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


class Expense(db.Model):
    __tablename__ = "expenses"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    expense_date = db.Column(db.Date, nullable=False, index=True)
    category = db.Column(db.String(30), nullable=False, index=True)
    amount = db.Column(db.Float, nullable=False)
    note = db.Column(db.String(200), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))


class CropMonitor(db.Model):
    """v20: one sown crop per row, owned by one user.

    db.create_all() creates this new table automatically on the existing
    Neon database; no manual migration is needed.
    """
    __tablename__ = "crop_monitors"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    crop_key = db.Column(db.String(40), nullable=False, index=True)
    sowing_date = db.Column(db.Date, nullable=False, index=True)
    note = db.Column(db.String(100), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))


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
    result = {
        "top3": top3,
        "best_crop": top3[0]["crop"],
        "best": top3[0],
        "fertilizer": fertilizer_suggestion(values["N"], values["P"], values["K"], lang),
        "fertilizer_qty": fertilizer_quantity(top3[0]["key"], values["N"], values["P"], values["K"]),
        "market": MARKET_PRICES.get(top3[0]["key"]),
        "irrigation": irrigation_tips(top3[0]["key"], lang),
        "pest": pest_alert(top3[0]["key"], lang),
        "inputs": values,
    }
    result["share_text"] = build_share_text(result, lang)
    result["share_url"] = "https://wa.me/?text=" + urllib.parse.quote(result["share_text"])
    return result


def build_share_text(result, lang):
    """WhatsApp / copy share text for a recommendation (v14)."""
    best, qty, market = result["best"], result["fertilizer_qty"], result.get("market")
    crop = best["crop"] + (f" ({best['tamil']})" if best.get("tamil") else "")
    if lang == "ta":
        lines = ["🌾 Smart Crop AI பரிந்துரை",
                 f"பரிந்துரைக்கப்பட்ட பயிர்: {crop} — {best['confidence']}% நம்பிக்கை",
                 f"உரம் (ஒரு ஏக்கர் மதிப்பீடு): யூரியா {qty['urea']} kg, DAP {qty['dap']} kg, MOP {qty['mop']} kg"]
        if market:
            lines.append(f"சந்தை விலை: ₹{market[0]}–₹{market[1]} / குவிண்டால் (தோராயம்)")
        lines.append(f"நீங்களும் முயற்சி செய்யுங்கள்: {LIVE_URL}")
    else:
        lines = ["🌾 Smart Crop AI Recommendation",
                 f"Recommended crop: {crop} — {best['confidence']}% confidence",
                 f"Fertilizer per acre (estimate): Urea {qty['urea']} kg, DAP {qty['dap']} kg, MOP {qty['mop']} kg"]
        if market:
            lines.append(f"Market price: ₹{market[0]}–₹{market[1]} per quintal (approx)")
        lines.append(f"Try it: {LIVE_URL}")
    return "\n".join(lines)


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


# ---------- Govt schemes + Irrigation tips (v13) ----------
# Scheme info is general guidance only; eligibility/amounts change.
# Farmers must confirm on the official site / agriculture office.
GOVT_SCHEMES = [
    {"emoji":"💸","name_en":"PM-KISAN","name_ta":"PM-KISAN (பிரதமர் கிசான்)",
     "benefit_en":"₹6,000 per year income support to eligible farmer families, paid in 3 instalments directly to bank account.",
     "benefit_ta":"தகுதியுள்ள விவசாய குடும்பங்களுக்கு ஆண்டுக்கு ₹6,000, 3 தவணைகளில் வங்கி கணக்கில் நேரடியாக.",
     "apply_en":"Apply / check status at pmkisan.gov.in or nearest CSC / agriculture office. eKYC is required.",
     "apply_ta":"pmkisan.gov.in அல்லது அருகிலுள்ள CSC / வேளாண் அலுவலகத்தில் விண்ணப்பிக்கவும். eKYC அவசியம்.",
     "link":"https://pmkisan.gov.in"},
    {"emoji":"🛡️","name_en":"PM Fasal Bima Yojana (Crop Insurance)","name_ta":"PM பயிர் காப்பீடு (Fasal Bima)",
     "benefit_en":"Crop insurance against drought, flood, pest and disease loss at low farmer premium for notified crops.",
     "benefit_ta":"வறட்சி, வெள்ளம், பூச்சி/நோய் இழப்புக்கு குறைந்த பிரீமியத்தில் பயிர் காப்பீடு.",
     "apply_en":"Enrol before the season cut-off at pmfby.gov.in, bank, CSC or agriculture office.",
     "apply_ta":"பருவ காலக்கெடுவுக்கு முன் pmfby.gov.in, வங்கி, CSC அல்லது வேளாண் அலுவலகத்தில் சேரவும்.",
     "link":"https://pmfby.gov.in"},
    {"emoji":"🧪","name_en":"Soil Health Card","name_ta":"மண் ஆரோக்கிய அட்டை (Soil Health Card)",
     "benefit_en":"Free soil testing report with NPK/pH status and fertilizer recommendation for your field.",
     "benefit_ta":"உங்கள் நிலத்தின் NPK/pH நிலை மற்றும் உர பரிந்துரையுடன் இலவச மண் பரிசோதனை அறிக்கை.",
     "apply_en":"Give soil sample at block agriculture office / soil testing lab; see soilhealth.dac.gov.in.",
     "apply_ta":"வட்டார வேளாண் அலுவலகம் / மண் பரிசோதனை ஆய்வகத்தில் மண் மாதிரி கொடுங்கள்; soilhealth.dac.gov.in பார்க்கவும்.",
     "link":"https://soilhealth.dac.gov.in"},
    {"emoji":"💳","name_en":"Kisan Credit Card (KCC)","name_ta":"கிசான் கடன் அட்டை (KCC)",
     "benefit_en":"Low-interest crop loan for seeds, fertilizer and farm expenses; interest subvention for timely repayment.",
     "benefit_ta":"விதை, உரம், பண்ணை செலவுகளுக்கு குறைந்த வட்டி பயிர் கடன்; சரியான நேரத்தில் திருப்பினால் வட்டி மானியம்.",
     "apply_en":"Apply at your bank / cooperative society with land and ID documents.",
     "apply_ta":"நில ஆவணம் மற்றும் அடையாள சான்றுடன் உங்கள் வங்கி / கூட்டுறவு சங்கத்தில் விண்ணப்பிக்கவும்.",
     "link":"https://www.myscheme.gov.in"},
    {"emoji":"💧","name_en":"Drip Irrigation Subsidy (PMKSY / TN)","name_ta":"சொட்டு நீர் பாசன மானியம் (PMKSY / TN)",
     "benefit_en":"Subsidy for drip/sprinkler installation to save water and improve yield (TN gives high subsidy to small/marginal farmers).",
     "benefit_ta":"நீர் சேமிப்பு மற்றும் மகசூலுக்கு சொட்டு/தெளிப்பு பாசன அமைக்க மானியம் (சிறு/குறு விவசாயிகளுக்கு TN-இல் அதிக மானியம்).",
     "apply_en":"Apply through block horticulture/agriculture office or tnagrisnet.tn.gov.in before installing.",
     "apply_ta":"அமைப்பதற்கு முன் வட்டார தோட்டக்கலை/வேளாண் அலுவலகம் அல்லது tnagrisnet.tn.gov.in மூலம் விண்ணப்பிக்கவும்.",
     "link":"https://www.tnagrisnet.tn.gov.in"},
    {"emoji":"⚡","name_en":"TN Free Electricity for Agriculture","name_ta":"TN விவசாயத்திற்கு இலவச மின்சாரம்",
     "benefit_en":"Tamil Nadu provides free electricity for agricultural pump sets for eligible farmers.",
     "benefit_ta":"தகுதியுள்ள விவசாயிகளின் பம்ப் செட்டுகளுக்கு தமிழ்நாடு அரசு இலவச மின்சாரம் வழங்குகிறது.",
     "apply_en":"Apply for agriculture service connection at TANGEDCO office / tangedco.gov.in.",
     "apply_ta":"TANGEDCO அலுவலகம் / tangedco.gov.in-இல் விவசாய மின் இணைப்புக்கு விண்ணப்பிக்கவும்.",
     "link":"https://www.tangedco.gov.in"},
    {"emoji":"🏪","name_en":"Uzhavar Sandhai / Regulated Market","name_ta":"உழவர் சந்தை / ஒழுங்குமுறை சந்தை",
     "benefit_en":"Sell produce directly to consumers / through regulated markets for better price without middlemen.",
     "benefit_ta":"இடைத்தரகர் இல்லாமல் நல்ல விலைக்கு நேரடியாக நுகர்வோருக்கு / ஒழுங்குமுறை சந்தையில் விற்கலாம்.",
     "apply_en":"Contact district agriculture marketing office for Uzhavar Sandhai stall / market details.",
     "apply_ta":"உழவர் சந்தை கடை / சந்தை விவரங்களுக்கு மாவட்ட வேளாண் விற்பனை அலுவலகத்தை அணுகவும்.",
     "link":"https://www.tn.gov.in"},
]

def govt_schemes(lang="en"):
    ta = (lang == "ta")
    return [{"emoji": x["emoji"],
             "name": x["name_ta"] if ta else x["name_en"],
             "benefit": x["benefit_ta"] if ta else x["benefit_en"],
             "apply": x["apply_ta"] if ta else x["apply_en"],
             "link": x["link"]} for x in GOVT_SCHEMES]

# crop -> (water_en, method_en, frequency_en, critical_en, water_ta, method_ta, frequency_ta, critical_ta)
IRRIGATION = {
 "rice": ("High, 1200-1500 mm","Flood / puddled field","Keep 2-5 cm standing water; drain before harvest","Tillering, panicle initiation, flowering",
          "அதிகம், 1200-1500 மிமீ","வெள்ளப் பாசனம் / சேற்று நிலம்","2-5 செ.மீ நீர் நிற்க வைக்கவும்; அறுவடைக்கு முன் வடிக்கவும்","தூர் பிடித்தல், கதிர் உருவாக்கம், பூக்கும் நிலை"),
 "maize": ("Medium, 500-800 mm","Furrow / drip","Every 7-10 days, no water stagnation","Knee-high, tasseling, grain filling",
          "நடுத்தரம், 500-800 மிமீ","பாத்தி / சொட்டு பாசனம்","7-10 நாட்களுக்கு ஒருமுறை, நீர் தேங்கக்கூடாது","முழங்கால் உயரம், பூ மலர்தல், தானியம் நிரம்புதல்"),
 "chickpea": ("Low, 300-400 mm","Sprinkler / light furrow","1-2 irrigations only if dry","Branching, pod filling",
          "குறைவு, 300-400 மிமீ","தெளிப்பு / லேசான பாத்தி","வறண்டால் மட்டும் 1-2 பாசனம்","கிளை விடுதல், காய் நிரம்புதல்"),
 "kidneybeans": ("Medium, 400-500 mm","Furrow / drip","Every 7-8 days, well-drained","Flowering, pod development",
          "நடுத்தரம், 400-500 மிமீ","பாத்தி / சொட்டு","7-8 நாட்களுக்கு ஒருமுறை, வடிகால் அவசியம்","பூக்கும் நிலை, காய் வளர்ச்சி"),
 "pigeonpeas": ("Low, 400-600 mm","Furrow, mostly rainfed","Only during long dry spell","Flowering, pod filling",
          "குறைவு, 400-600 மிமீ","பாத்தி, பெரும்பாலும் மானாவாரி","நீண்ட வறட்சியில் மட்டும்","பூக்கும் நிலை, காய் நிரம்புதல்"),
 "mothbeans": ("Low, 250-350 mm","Rainfed / sprinkler","Rarely; avoid excess water","Flowering",
          "குறைவு, 250-350 மிமீ","மானாவாரி / தெளிப்பு","அரிதாக; அதிக நீர் கூடாது","பூக்கும் நிலை"),
 "mungbean": ("Low, 350-450 mm","Sprinkler / furrow","Every 10-12 days if dry","Flowering, pod filling",
          "குறைவு, 350-450 மிமீ","தெளிப்பு / பாத்தி","வறண்டால் 10-12 நாட்களுக்கு ஒருமுறை","பூக்கும் நிலை, காய் நிரம்புதல்"),
 "blackgram": ("Low, 350-450 mm","Sprinkler / furrow","Every 10-12 days if dry","Flowering, pod filling",
          "குறைவு, 350-450 மிமீ","தெளிப்பு / பாத்தி","வறண்டால் 10-12 நாட்களுக்கு ஒருமுறை","பூக்கும் நிலை, காய் நிரம்புதல்"),
 "lentil": ("Low, 300-400 mm","Sprinkler / light furrow","1-2 irrigations if dry","Branching, pod filling",
          "குறைவு, 300-400 மிமீ","தெளிப்பு / லேசான பாத்தி","வறண்டால் 1-2 பாசனம்","கிளை விடுதல், காய் நிரம்புதல்"),
 "pomegranate": ("Medium, 600-800 mm","Drip (best)","Daily/every 2 days drip, reduce at flowering stress period as advised","Fruit set, fruit growth",
          "நடுத்தரம், 600-800 மிமீ","சொட்டு பாசனம் (சிறந்தது)","தினமும்/2 நாட்களுக்கு ஒருமுறை சொட்டு","பழம் பிடித்தல், பழ வளர்ச்சி"),
 "banana": ("High, 1500-2000 mm","Drip / basin","Frequent, keep soil always moist","Bunch emergence, fruit filling",
          "அதிகம், 1500-2000 மிமீ","சொட்டு / வட்டப் பாத்தி","அடிக்கடி, மண் எப்போதும் ஈரமாக","குலை வெளிவருதல், பழம் நிரம்புதல்"),
 "mango": ("Medium, 800-1000 mm","Drip / basin","Every 10-15 days in dry season; stop before flowering","Fruit set, fruit growth",
          "நடுத்தரம், 800-1000 மிமீ","சொட்டு / வட்டப் பாத்தி","வறண்ட காலத்தில் 10-15 நாட்களுக்கு ஒருமுறை; பூக்கும் முன் நிறுத்தவும்","பழம் பிடித்தல், பழ வளர்ச்சி"),
 "grapes": ("Medium, 600-900 mm","Drip","Regular drip; reduce near harvest for sweetness","Berry set, berry growth",
          "நடுத்தரம், 600-900 மிமீ","சொட்டு பாசனம்","வழக்கமான சொட்டு; அறுவடை நெருங்கும்போது குறைக்கவும்","பழம் பிடித்தல், பழ வளர்ச்சி"),
 "watermelon": ("Medium, 400-600 mm","Drip / furrow","Every 5-7 days; reduce near harvest","Vine growth, fruit enlargement",
          "நடுத்தரம், 400-600 மிமீ","சொட்டு / பாத்தி","5-7 நாட்களுக்கு ஒருமுறை; அறுவடை நெருங்கும்போது குறைக்கவும்","கொடி வளர்ச்சி, பழம் பெரிதாகுதல்"),
 "muskmelon": ("Medium, 400-550 mm","Drip / furrow","Every 5-7 days; reduce near harvest","Flowering, fruit enlargement",
          "நடுத்தரம், 400-550 மிமீ","சொட்டு / பாத்தி","5-7 நாட்களுக்கு ஒருமுறை; அறுவடை நெருங்கும்போது குறைக்கவும்","பூக்கும் நிலை, பழம் பெரிதாகுதல்"),
 "apple": ("Medium, 700-900 mm","Drip / basin","Every 10-14 days in dry season","Fruit set, fruit growth",
          "நடுத்தரம், 700-900 மிமீ","சொட்டு / வட்டப் பாத்தி","வறண்ட காலத்தில் 10-14 நாட்களுக்கு ஒருமுறை","பழம் பிடித்தல், பழ வளர்ச்சி"),
 "orange": ("Medium, 900-1100 mm","Drip / basin","Every 7-10 days in dry season","Flowering, fruit growth",
          "நடுத்தரம், 900-1100 மிமீ","சொட்டு / வட்டப் பாத்தி","வறண்ட காலத்தில் 7-10 நாட்களுக்கு ஒருமுறை","பூக்கும் நிலை, பழ வளர்ச்சி"),
 "papaya": ("Medium, 1000-1400 mm","Drip / basin","Every 4-6 days, no waterlogging","Flowering, fruit growth",
          "நடுத்தரம், 1000-1400 மிமீ","சொட்டு / வட்டப் பாத்தி","4-6 நாட்களுக்கு ஒருமுறை, நீர் தேங்கக்கூடாது","பூக்கும் நிலை, பழ வளர்ச்சி"),
 "coconut": ("High, 1300-1600 mm","Basin / drip","Every 4-7 days in summer, mulching helps","Year-round; summer is critical",
          "அதிகம், 1300-1600 மிமீ","வட்டப் பாத்தி / சொட்டு","கோடையில் 4-7 நாட்களுக்கு ஒருமுறை, மூடாக்கு உதவும்","ஆண்டு முழுவதும்; கோடை முக்கியம்"),
 "cotton": ("Medium, 600-900 mm","Furrow / drip","Every 10-14 days, avoid excess at boll opening","Squaring, flowering, boll formation",
          "நடுத்தரம், 600-900 மிமீ","பாத்தி / சொட்டு","10-14 நாட்களுக்கு ஒருமுறை, காய் வெடிக்கும்போது அதிகம் கூடாது","மொட்டு, பூ, காய் உருவாக்கம்"),
 "jute": ("High, 1200-1500 mm","Flood / furrow","Keep soil moist, high humidity needed","Early growth, fibre stage",
          "அதிகம், 1200-1500 மிமீ","வெள்ள / பாத்தி பாசனம்","மண் ஈரமாக, அதிக ஈரப்பதம் தேவை","ஆரம்ப வளர்ச்சி, நார் நிலை"),
 "coffee": ("Medium, 1200-1500 mm","Sprinkler / drip","Blossom shower + backing showers in dry season","Flowering, berry development",
          "நடுத்தரம், 1200-1500 மிமீ","தெளிப்பு / சொட்டு","வறண்ட காலத்தில் பூ மழை + தொடர் பாசனம்","பூக்கும் நிலை, பழ வளர்ச்சி"),
}

def irrigation_tips(crop_key, lang="en"):
    row = IRRIGATION.get((crop_key or "").lower())
    if not row:
        row = ("Medium","Drip / furrow","Water when topsoil is dry","Flowering stage",
               "நடுத்தரம்","சொட்டு / பாத்தி","மேல் மண் வறண்டால் நீர் விடவும்","பூக்கும் நிலை")
    if lang == "ta":
        return {"water": row[4], "method": row[5], "frequency": row[6], "critical": row[7]}
    return {"water": row[0], "method": row[1], "frequency": row[2], "critical": row[3]}



# ---------- Season calendar + Pest alert + Crop comparison (v16) ----------
# General Tamil Nadu guidance only. Sowing windows shift by district,
# rainfall and variety; confirm with the local agriculture office.
SEASON_CALENDAR = [
 {"month":1,"en":"January","ta":"ஜனவரி","season_en":"Rabi / Navarai","season_ta":"ரபி / நவரை","crops":["chickpea","lentil","blackgram","mungbean","watermelon","muskmelon"],"note_en":"Cool-season pulses and early summer melons; protect young crops from dew-borne disease.","note_ta":"குளிர்கால பயறு வகைகள் மற்றும் முன் கோடை முலாம் பழங்கள்; பனியால் வரும் நோயை கவனியுங்கள்."},
 {"month":2,"en":"February","ta":"பிப்ரவரி","season_en":"Navarai / Summer","season_ta":"நவரை / கோடை","crops":["mungbean","blackgram","watermelon","muskmelon","banana","papaya"],"note_en":"Short-duration pulses and melons do well with assured irrigation.","note_ta":"பாசன வசதி இருந்தால் குறுகிய கால பயறும் முலாம் பழமும் நன்றாக வரும்."},
 {"month":3,"en":"March","ta":"மார்ச்","season_en":"Zaid / Summer","season_ta":"ஜெய்த் / கோடை","crops":["mungbean","watermelon","muskmelon","banana","papaya","maize"],"note_en":"Summer crops need frequent light irrigation and mulching.","note_ta":"கோடை பயிர்களுக்கு அடிக்கடி லேசான பாசனமும் மூடாக்கும் தேவை."},
 {"month":4,"en":"April","ta":"ஏப்ரல்","season_en":"Summer","season_ta":"கோடை","crops":["watermelon","muskmelon","mungbean","banana","papaya"],"note_en":"Heat is high; irrigate morning/evening and watch for fruit fly in melons.","note_ta":"வெப்பம் அதிகம்; காலை/மாலை பாசனம் செய்து முலாம் பழத்தில் பழ ஈயை கவனியுங்கள்."},
 {"month":5,"en":"May","ta":"மே","season_en":"Summer / Kharif preparation","season_ta":"கோடை / காரிஃப் தயாரிப்பு","crops":["banana","papaya","coconut","mungbean","blackgram"],"note_en":"Prepare fields, seed and nursery plans before the south-west monsoon.","note_ta":"தென்மேற்கு பருவமழைக்கு முன் நிலம், விதை, நாற்றங்கால் திட்டத்தை தயார் செய்யுங்கள்."},
 {"month":6,"en":"June","ta":"ஜூன்","season_en":"Kharif / Kuruvai","season_ta":"காரிஃப் / குறுவை","crops":["rice","maize","pigeonpeas","cotton","blackgram","mungbean"],"note_en":"Kuruvai rice and Kharif sowing begin where water is assured.","note_ta":"நீர் வசதி உள்ள இடங்களில் குறுவை நெல் மற்றும் காரிஃப் விதைப்பு தொடங்கும்."},
 {"month":7,"en":"July","ta":"ஜூலை","season_en":"Kharif / Kuruvai","season_ta":"காரிஃப் / குறுவை","crops":["rice","maize","cotton","pigeonpeas","mungbean","jute"],"note_en":"Main Kharif sowing month; ensure drainage after heavy rain.","note_ta":"முக்கிய காரிஃப் விதைப்பு மாதம்; கனமழைக்கு பின் வடிகாலை உறுதி செய்யுங்கள்."},
 {"month":8,"en":"August","ta":"ஆகஸ்ட்","season_en":"Kharif / Samba start","season_ta":"காரிஃப் / சம்பா தொடக்கம்","crops":["rice","maize","cotton","banana","blackgram"],"note_en":"Samba rice nursery/transplanting starts in many TN districts.","note_ta":"பல TN மாவட்டங்களில் சம்பா நெல் நாற்றங்கால்/நடவு தொடங்கும்."},
 {"month":9,"en":"September","ta":"செப்டம்பர்","season_en":"Samba","season_ta":"சம்பா","crops":["rice","maize","cotton","pigeonpeas","blackgram"],"note_en":"Samba rice establishment; monitor stem borer and leaf folder.","note_ta":"சம்பா நெல் நிலைநிறுத்தம்; தண்டு துளைப்பான், இலை சுருட்டுப் புழுவை கவனியுங்கள்."},
 {"month":10,"en":"October","ta":"அக்டோபர்","season_en":"Samba / Rabi","season_ta":"சம்பா / ரபி","crops":["rice","chickpea","lentil","maize","cotton"],"note_en":"North-east monsoon period in TN; watch drainage and disease after rain.","note_ta":"TN-இல் வடகிழக்கு பருவமழை காலம்; மழைக்கு பின் வடிகால் மற்றும் நோயை கவனியுங்கள்."},
 {"month":11,"en":"November","ta":"நவம்பர்","season_en":"Rabi / Samba","season_ta":"ரபி / சம்பா","crops":["rice","chickpea","lentil","blackgram","maize"],"note_en":"Rabi pulses sowing and Samba rice care; avoid excess nitrogen.","note_ta":"ரபி பயறு விதைப்பு மற்றும் சம்பா நெல் பராமரிப்பு; அதிக நைட்ரஜன் கூடாது."},
 {"month":12,"en":"December","ta":"டிசம்பர்","season_en":"Rabi / Navarai","season_ta":"ரபி / நவரை","crops":["chickpea","lentil","blackgram","mungbean","watermelon"],"note_en":"Cool season suits pulses; Navarai planning starts where irrigation is available.","note_ta":"குளிர் காலம் பயறு வகைகளுக்கு ஏற்றது; பாசனம் உள்ள இடங்களில் நவரை திட்டம் தொடங்கலாம்."},
]

def current_month_ist():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Kolkata")).month
    except Exception:
        return datetime.now(timezone.utc).month

def season_calendar(lang="en"):
    ta=(lang=="ta"); cur=current_month_ist(); out=[]
    for row in SEASON_CALENDAR:
        crops=[]
        for key in row["crops"]:
            info=CROP_DETAILS.get(key,("🌱",key.title()))
            crops.append(f"{info[0]} {info[1] if ta else key.title()}")
        out.append({"month":row["month"],"name":row["ta"] if ta else row["en"],
                    "season":row["season_ta"] if ta else row["season_en"],
                    "crops":crops,"note":row["note_ta"] if ta else row["note_en"],
                    "is_current":row["month"]==cur})
    return out

# crop -> pests_en, prevention_en, pests_ta, prevention_ta
PEST_ALERTS = {
 "rice":("Stem borer, brown planthopper, leaf folder","Use pheromone/light traps, avoid excess nitrogen, drain field briefly if planthopper builds up, protect natural enemies (spiders).","தண்டு துளைப்பான், பழுப்பு தத்துப்பூச்சி, இலை சுருட்டுப் புழு","இனக்கவர்ச்சி/விளக்குப் பொறி பயன்படுத்துங்கள், அதிக நைட்ரஜன் கூடாது, தத்துப்பூச்சி அதிகமானால் சிறிது நீர் வடிக்கவும், சிலந்தி போன்ற நன்மை பூச்சிகளை காப்பாற்றுங்கள்."),
 "maize":("Fall armyworm, stem borer","Scout whorls twice a week, remove egg masses, use neem-based spray early as advised.","படைப்புழு (Fall armyworm), தண்டு துளைப்பான்","வாரம் இருமுறை குருத்தை பாருங்கள், முட்டை குவியலை அகற்றுங்கள், ஆரம்பத்தில் வேப்ப எண்ணெய் தெளிப்பு ஆலோசனைப்படி."),
 "chickpea":("Pod borer, aphids","Pheromone traps, bird perches, spray only above threshold as advised.","காய் துளைப்பான், அசுவினி","இனக்கவர்ச்சி பொறி, பறவை அமர்வு கம்பு, அளவு மீறினால் மட்டும் ஆலோசனைப்படி தெளிக்கவும்."),
 "kidneybeans":("Aphids, whitefly, pod borer","Yellow sticky traps, remove infested shoots, avoid excess nitrogen.","அசுவினி, வெள்ளை ஈ, காய் துளைப்பான்","மஞ்சள் ஒட்டுப் பொறி, பாதித்த தளிர்களை அகற்றுங்கள், அதிக நைட்ரஜன் கூடாது."),
 "pigeonpeas":("Pod borer, pod fly","Pheromone traps, timely harvest, remove damaged pods.","காய் துளைப்பான், காய் ஈ","இனக்கவர்ச்சி பொறி, சரியான நேர அறுவடை, பாதித்த காய்களை அகற்றுங்கள்."),
 "mothbeans":("Whitefly, aphids","Yellow sticky traps, weed-free field, balanced fertilizer.","வெள்ளை ஈ, அசுவினி","மஞ்சள் ஒட்டுப் பொறி, களை இல்லாத நிலம், சமச்சீர் உரம்."),
 "mungbean":("Whitefly (yellow mosaic), pod borer","Use resistant variety, yellow sticky traps, remove virus-affected plants early.","வெள்ளை ஈ (மஞ்சள் மொசைக்), காய் துளைப்பான்","எதிர்ப்பு ரகம், மஞ்சள் ஒட்டுப் பொறி, வைரஸ் பாதித்த செடிகளை ஆரம்பத்தில் அகற்றுங்கள்."),
 "blackgram":("Whitefly (yellow mosaic), aphids","Resistant variety, sticky traps, remove affected plants.","வெள்ளை ஈ (மஞ்சள் மொசைக்), அசுவினி","எதிர்ப்பு ரகம், ஒட்டுப் பொறி, பாதித்த செடிகளை அகற்றுங்கள்."),
 "lentil":("Aphids, pod borer","Monitor flowering stage, conserve ladybird beetles, threshold-based spray.","அசுவினி, காய் துளைப்பான்","பூக்கும் நிலையை கவனியுங்கள், பொறி வண்டுகளை காப்பாற்றுங்கள், அளவு மீறினால் தெளிக்கவும்."),
 "pomegranate":("Fruit borer, thrips, bacterial blight","Bag young fruits, prune for airflow, remove fallen infected fruits.","பழ துளைப்பான், இலைப்பேன், பாக்டீரியா கருகல்","இளம் பழங்களுக்கு பை கட்டுங்கள், காற்றோட்டத்திற்கு கவாத்து, விழுந்த பாதித்த பழங்களை அகற்றுங்கள்."),
 "banana":("Rhizome weevil, nematodes, sigatoka leaf spot","Use healthy suckers, paring + treatment as advised, remove dried leaves.","கிழங்கு வண்டு, நூற்புழு, சிகடோகா இலைப் புள்ளி","ஆரோக்கியமான கன்று, ஆலோசனைப்படி சுத்தம்/சிகிச்சை, காய்ந்த இலைகளை அகற்றுங்கள்."),
 "mango":("Mango hopper, fruit fly, powdery mildew","Prune canopy, fruit-fly traps, collect fallen fruits daily.","மாம்பழ தத்துப்பூச்சி, பழ ஈ, சாம்பல் நோய்","கிளை கவாத்து, பழ ஈ பொறி, விழுந்த பழங்களை தினமும் அகற்றுங்கள்."),
 "grapes":("Thrips, mealybug, downy mildew","Canopy management, sticky traps, avoid excess humidity in canopy.","இலைப்பேன், மாவுப்பூச்சி, அடிச்சாம்பல் நோய்","கொடி மேலாண்மை, ஒட்டுப் பொறி, கொடியில் அதிக ஈரப்பதம் கூடாது."),
 "watermelon":("Fruit fly, red pumpkin beetle, aphids","Pheromone/cue-lure traps, bag fruits, remove damaged fruits.","பழ ஈ, சிவப்பு பூசணி வண்டு, அசுவினி","பழ ஈ பொறி, பழங்களுக்கு பை, பாதித்த பழங்களை அகற்றுங்கள்."),
 "muskmelon":("Fruit fly, aphids, whitefly","Traps, net/bag fruits, weed control.","பழ ஈ, அசுவினி, வெள்ளை ஈ","பொறிகள், பழங்களுக்கு வலை/பை, களை கட்டுப்பாடு."),
 "apple":("Codling moth, aphids, scab (hill areas)","Orchard sanitation, traps, dormant pruning as advised locally.","கோட்லிங் அந்துப்பூச்சி, அசுவினி, சொறி நோய் (மலை பகுதி)","தோட்ட சுத்தம், பொறிகள், உள்ளூர் ஆலோசனைப்படி கவாத்து."),
 "orange":("Citrus psylla, fruit fly, canker","Remove infected twigs, traps, balanced nutrition.","சிட்ரஸ் சைல்லா, பழ ஈ, கேங்கர் நோய்","பாதித்த கிளைகளை அகற்றுங்கள், பொறிகள், சமச்சீர் ஊட்டம்."),
 "papaya":("Mealybug, whitefly, ring spot virus","Remove virus plants, sticky traps, avoid planting near old papaya.","மாவுப்பூச்சி, வெள்ளை ஈ, வளையப் புள்ளி வைரஸ்","வைரஸ் செடிகளை அகற்றுங்கள், ஒட்டுப் பொறி, பழைய பப்பாளி அருகில் நடாதீர்கள்."),
 "coconut":("Rhinoceros beetle, red palm weevil, eriophyid mite","Clean crown, hook out beetles, pheromone traps for weevil, never wound trunk.","காண்டாமிருக வண்டு, செம்பனை வண்டு, ஈரியோஃபைட் சிலந்தி","மர உச்சியை சுத்தம் செய்யுங்கள், வண்டுகளை எடுங்கள், இனக்கவர்ச்சி பொறி, தண்டில் காயம் கூடாது."),
 "cotton":("Pink bollworm, whitefly, jassids","Pheromone traps, refuge crop, avoid late-season excess nitrogen, destroy crop residue.","இளஞ்சிவப்பு காய்ப்புழு, வெள்ளை ஈ, இலை தத்துப்பூச்சி","இனக்கவர்ச்சி பொறி, அடைக்கல பயிர், தாமதமாக அதிக நைட்ரஜன் கூடாது, பயிர் கழிவை அழிக்கவும்."),
 "jute":("Hairy caterpillar, stem weevil","Collect egg masses/larvae early, field sanitation.","முடி கம்பளிப்பூச்சி, தண்டு வண்டு","முட்டை/புழுக்களை ஆரம்பத்தில் சேகரித்து அழிக்கவும், நில சுத்தம்."),
 "coffee":("Coffee berry borer, white stem borer","Timely harvest, collect fallen berries, shade regulation.","காபி பழ துளைப்பான், வெள்ளை தண்டு துளைப்பான்","சரியான அறுவடை, விழுந்த பழங்களை சேகரிக்கவும், நிழல் கட்டுப்பாடு."),
}

def pest_alert(crop_key, lang="en"):
    key=(crop_key or "").lower(); ta=(lang=="ta")
    row=PEST_ALERTS.get(key)
    info=CROP_DETAILS.get(key,("🌱",key.title()))
    if not row:
        row=("Common sucking pests and caterpillars","Scout weekly, use traps, spray only above threshold as advised.",
             "பொதுவான உறிஞ்சும் பூச்சிகள் மற்றும் கம்பளிப்பூச்சிகள்","வாரம் ஒருமுறை கவனியுங்கள், பொறிகள் பயன்படுத்துங்கள், அளவு மீறினால் மட்டும் தெளிக்கவும்.")
    cal=[r for r in SEASON_CALENDAR if r["month"]==current_month_ist()][0]
    return {"key":key,"crop":info[1] if ta else key.title(),"emoji":info[0],
            "pests":row[2] if ta else row[0],
            "prevention":row[3] if ta else row[1],
            "season":cal["season_ta"] if ta else cal["season_en"],
            "month":cal["ta"] if ta else cal["en"]}

def crop_options(lang="en"):
    ta=(lang=="ta")
    return [{"key":k,"label":f"{v[0]} {v[1] if ta else k.title()}"} for k,v in CROP_DETAILS.items()]

def crop_compare(key, lang="en"):
    key=(key or "").lower(); ta=(lang=="ta")
    emoji,tamil,season,water,duration,tip=CROP_DETAILS.get(key,("🌱",key.title(),"-","-","-","-"))
    need=CROP_NPK_NEED.get(key,(100,50,50))
    qty=fertilizer_quantity(key,0,0,0)  # full-dose estimate if soil had zero
    return {"key":key,"crop":tamil if ta else key.title(),"name_en":key.title(),
            "tamil":tamil,"emoji":emoji,"season":season,"water":water,
            "duration":duration,"tip":tip,"market":MARKET_PRICES.get(key),
            "need":need,"qty":qty,"irrigation":irrigation_tips(key,lang),
            "pest":pest_alert(key,lang)}


def dashboard_stats(lang="en"):
    """Safe aggregate stats for dashboard; never crash home if DB hiccups."""
    stats={"total_farmers":0,"total_recommendations":0,"my_recommendations":0,
           "top_crops":[],"recent":[]}
    try:
        from sqlalchemy import func
        stats["total_farmers"]=db.session.query(func.count(User.id)).scalar() or 0
        stats["total_recommendations"]=db.session.query(func.count(Prediction.id)).scalar() or 0
        uid=session.get("user_id")
        if uid:
            stats["my_recommendations"]=(db.session.query(func.count(Prediction.id))
                .filter(Prediction.user_id==uid).scalar() or 0)
        rows=(db.session.query(Prediction.best_crop, func.count(Prediction.id))
              .filter(Prediction.best_crop.isnot(None))
              .group_by(Prediction.best_crop)
              .order_by(func.count(Prediction.id).desc()).limit(5).all())
        top=max([c for _,c in rows], default=0) or 1
        for crop,count in rows:
            info=CROP_DETAILS.get((crop or "").lower(), ())
            name=info[1] if lang=="ta" and len(info)>1 else (crop or "").title()
            stats["top_crops"].append({"crop":name,"count":count,
                                       "percent":round(count*100/top)})
        recent=(Prediction.query.order_by(Prediction.created_at.desc()).limit(5).all())
        for r in recent:
            info=CROP_DETAILS.get((r.best_crop or "").lower(), ())
            name=info[1] if lang=="ta" and len(info)>1 else (r.best_crop or "").title()
            when=""
            if r.created_at:
                try:
                    from zoneinfo import ZoneInfo
                    dt=r.created_at
                    if dt.tzinfo is None: dt=dt.replace(tzinfo=timezone.utc)
                    when=dt.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %I:%M %p")
                except Exception:
                    when=r.created_at.strftime("%d %b %Y")
            stats["recent"].append({"crop":name,"confidence":r.best_confidence,"when":when})
    except Exception as exc:
        print(f"Dashboard stats failed: {exc}")
        db.session.rollback()
    return stats


def render_home(lang, result=None, error=None, form_values=None, soil=None, soil_error=None,
                weather=None, weather_error=None, leaf=None, leaf_error=None,
                comparison=None, compare_error=None, pest_result=None,
                compare_crop1="rice", compare_crop2="maize", pest_crop="rice",
                profit=None, profit_error=None, profit_inputs=None,
                rain=None, rain_error=None, rain_district="",
                expense_msg=None, expense_error=None, expense_inputs=None,
                shop=None, shop_error=None, shop_district="",
                monitor_msg=None, monitor_error=None, monitor_inputs=None):
    return render_template("index.html", fields=FIELDS, result=result, error=error,
                           form_values=form_values or {}, soil=soil, soil_error=soil_error,
                           weather=weather, weather_error=weather_error,
                           leaf=leaf, leaf_error=leaf_error,
                           market_prices=market_price_list(), schemes=govt_schemes(lang),
                           districts=TN_DISTRICTS, dashboard=dashboard_stats(lang),
                           season_calendar=season_calendar(lang),
                           crop_options=crop_options(lang),
                           comparison=comparison, compare_error=compare_error,
                           pest_result=pest_result, compare_crop1=compare_crop1,
                           compare_crop2=compare_crop2, pest_crop=pest_crop,
                           profit=profit, profit_error=profit_error,
                           profit_inputs=profit_inputs or {},
                           rain=rain, rain_error=rain_error,
                           rain_district=rain_district,
                           expenses=expense_summary(lang),
                           expense_categories=EXPENSE_CATEGORIES,
                           expense_msg=expense_msg, expense_error=expense_error,
                           expense_inputs=expense_inputs or {},
                           today_ist=today_ist().isoformat(),
                           shop=shop, shop_error=shop_error,
                           shop_district=shop_district,
                           monitors=crop_monitor_summary(lang),
                           monitor_msg=monitor_msg, monitor_error=monitor_error,
                           monitor_inputs=monitor_inputs or {},
                           lang=lang, t=TEXT[lang],
                           user=current_user())


@app.route("/compare", methods=["POST"])
@login_required
def compare_crops():
    lang=get_lang(request.form)
    c1=(request.form.get("crop1") or "rice").strip().lower()
    c2=(request.form.get("crop2") or "maize").strip().lower()
    if c1 not in CROP_DETAILS or c2 not in CROP_DETAILS:
        msg="Rendu crop-um select pannunga." if lang=="en" else "இரண்டு பயிர்களையும் தேர்வு செய்யுங்கள்."
        return render_home(lang, compare_error=msg, compare_crop1=c1, compare_crop2=c2)
    if c1==c2:
        msg=("Rendu vera vera crop select pannunga compare panna." if lang=="en"
             else "ஒப்பிட இரண்டு வேறு வேறு பயிர்களை தேர்வு செய்யுங்கள்.")
        return render_home(lang, compare_error=msg, compare_crop1=c1, compare_crop2=c2)
    return render_home(lang, comparison=[crop_compare(c1,lang),crop_compare(c2,lang)],
                       compare_crop1=c1, compare_crop2=c2)


@app.route("/pest-alert", methods=["POST"])
@login_required
def pest_alert_route():
    lang=get_lang(request.form)
    crop=(request.form.get("pest_crop") or "rice").strip().lower()
    if crop not in CROP_DETAILS:
        crop="rice"
    return render_home(lang, pest_result=pest_alert(crop,lang), pest_crop=crop)



# ---------- Profit calculator + Rain alert (v17) ----------
def _money(value):
    """Indian-style readable rupees, e.g. 1,23,456 (simple grouping)."""
    value = int(round(float(value)))
    sign = "-" if value < 0 else ""
    digits = str(abs(value))
    if len(digits) <= 3:
        return sign + digits
    last3, rest = digits[-3:], digits[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:]); rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return sign + ",".join(parts + [last3])


def profit_calculation(crop_key, acres, yield_q, price, expenses, lang="en"):
    """Estimate only: income/expense/profit per acre and total.

    expenses are PER ACRE (seed, fertilizer, labour, other).
    Real profit changes with actual yield, mandi price and costs.
    """
    ta = (lang == "ta")
    info = CROP_DETAILS.get(crop_key, ("🌱", crop_key.title()))
    income_acre = yield_q * price
    expense_acre = sum(expenses.values())
    profit_acre = income_acre - expense_acre
    return {
        "crop_key": crop_key, "emoji": info[0],
        "crop": info[1] if ta else crop_key.title(),
        "acres": acres, "yield_q": yield_q, "price": price,
        "expenses": expenses,
        "income_acre": _money(income_acre),
        "expense_acre": _money(expense_acre),
        "profit_acre": _money(profit_acre),
        "income_total": _money(income_acre * acres),
        "expense_total": _money(expense_acre * acres),
        "profit_total": _money(profit_acre * acres),
        "is_profit": profit_acre >= 0,
        "margin_pct": round(profit_acre * 100 / income_acre, 1) if income_acre else 0,
    }


@app.route("/profit", methods=["POST"])
@login_required
def profit_route():
    lang = get_lang(request.form)
    crop = (request.form.get("profit_crop") or "rice").strip().lower()
    if crop not in CROP_DETAILS:
        crop = "rice"
    raw = {name: (request.form.get(name) or "").strip() for name in
           ("acres", "yield_q", "price", "seed_cost", "fertilizer_cost",
            "labour_cost", "other_cost")}
    inputs = dict(raw); inputs["profit_crop"] = crop
    try:
        acres = float(raw["acres"]); yield_q = float(raw["yield_q"])
        price = float(raw["price"])
        expenses = {
            "seed": float(raw["seed_cost"] or 0),
            "fertilizer": float(raw["fertilizer_cost"] or 0),
            "labour": float(raw["labour_cost"] or 0),
            "other": float(raw["other_cost"] or 0),
        }
    except ValueError:
        msg = ("Ella box-layum number mattum enter pannunga." if lang == "en"
               else "எல்லா பெட்டியிலும் எண் மட்டும் உள்ளிடுங்கள்.")
        return render_home(lang, profit_error=msg, profit_inputs=inputs)
    if not (0 < acres <= 1000 and 0 <= yield_q <= 1000 and 0 <= price <= 1000000
            and all(0 <= v <= 10000000 for v in expenses.values())):
        msg = ("Value sariya enter pannunga: acre 0 vida adhigam irukanum, "
               "selavu minus vara koodadhu." if lang == "en" else
               "மதிப்பை சரியாக உள்ளிடுங்கள்: ஏக்கர் 0-ஐ விட அதிகம் இருக்க வேண்டும், "
               "செலவு மைனஸ் வரக்கூடாது.")
        return render_home(lang, profit_error=msg, profit_inputs=inputs)
    result = profit_calculation(crop, acres, yield_q, price, expenses, lang)
    return render_home(lang, profit=result, profit_inputs=inputs)


_WEEKDAY_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_WEEKDAY_TA = ["திங்கள்", "செவ்வாய்", "புதன்", "வியாழன்", "வெள்ளி", "சனி", "ஞாயிறு"]
_MONTH_TA = ["ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்", "ஜூலை",
             "ஆகஸ்ட்", "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்"]


def _rain_day_label(day, lang):
    if lang == "ta":
        return f"{_WEEKDAY_TA[day.weekday()]}, {day.day} {_MONTH_TA[day.month - 1]}"
    return day.strftime("%A, %d %b")


def _rain_advice(days, lang):
    ta = (lang == "ta")
    total = sum(d["mm"] for d in days)
    max_day = max([d["mm"] for d in days], default=0)
    max_chance = max([d["chance"] or 0 for d in days], default=0)
    if max_day >= 20 or total >= 50:
        level = "heavy"
        advice = ("கனமழை வாய்ப்பு உள்ளது. வடிகால் சரி செய்யுங்கள், உரம்/மருந்து "
                  "தெளிப்பதையும் அறுவடையையும் தள்ளி வையுங்கள், பாசனம் வேண்டாம்."
                  if ta else
                  "Heavy rain expected. Clear field drainage, postpone fertilizer, "
                  "spraying and harvest, and do not irrigate.")
    elif total >= 10 or max_chance >= 60:
        level = "moderate"
        advice = ("மழை வாய்ப்பு நல்லது. பாசனத்தை தள்ளி வையுங்கள், உரம் இடுவதற்கு "
                  "முன் மழை நிலவரம் பாருங்கள், வடிகால் தயாராக வையுங்கள்."
                  if ta else
                  "Good rain chance. Postpone irrigation, check rain before "
                  "applying fertilizer, and keep drainage ready.")
    elif total > 0 or max_chance >= 30:
        level = "light"
        advice = ("லேசான மழை வாய்ப்பு. வழக்கமான பாசனம் தொடரலாம், ஆனால் மண் "
                  "ஈரம் பார்த்து நீர் விடுங்கள்."
                  if ta else
                  "Light rain possible. Continue normal irrigation, but check "
                  "soil moisture before watering.")
    else:
        level = "dry"
        advice = ("மழை வாய்ப்பு குறைவு. பயிருக்கு தேவையான பாசனம் கொடுங்கள், "
                  "மூடாக்கு போட்டு ஈரம் காப்பாற்றுங்கள்."
                  if ta else
                  "Low rain chance. Give irrigation as the crop needs and use "
                  "mulching to save soil moisture.")
    return level, advice, round(total, 1)


def fetch_rain_forecast(lat, lon, lang="en"):
    """Next 3-7 days rain forecast, multi-source like fetch_weather.

    1) Open-Meteo daily precipitation + probability (7 days).
    2) MET Norway hourly precipitation aggregated by IST date.
    3) wttr.in (3 days). Raises only if every source fails.
    Forecast is an estimate and can change; it is not an IMD warning.
    """
    errors = []
    # --- Source 1: Open-Meteo ---
    try:
        url = ("https://api.open-meteo.com/v1/forecast"
               f"?latitude={lat}&longitude={lon}"
               "&daily=precipitation_sum,precipitation_probability_max"
               "&forecast_days=7&timezone=Asia%2FKolkata")
        data = _weather_get_json(url, timeout=8)
        daily = data.get("daily") or {}
        dates = daily.get("time") or []
        sums = daily.get("precipitation_sum") or []
        chances = daily.get("precipitation_probability_max") or []
        days = []
        for i, ds in enumerate(dates[:7]):
            day = date.fromisoformat(ds)
            days.append({"label": _rain_day_label(day, lang),
                         "mm": round(float(sums[i] or 0), 1) if i < len(sums) else 0,
                         "chance": int(chances[i]) if i < len(chances) and chances[i] is not None else None})
        if not days:
            raise ValueError("open-meteo empty forecast")
        level, advice, total = _rain_advice(days, lang)
        return {"days": days, "total_mm": total, "level": level,
                "advice": advice, "source": "Open-Meteo"}
    except Exception as exc:
        errors.append(f"open-meteo: {type(exc).__name__} {exc}")
    # --- Source 2: MET Norway ---
    try:
        url = ("https://api.met.no/weatherapi/locationforecast/2.0/compact"
               f"?lat={float(lat):.4f}&lon={float(lon):.4f}")
        data = _weather_get_json(url, timeout=8)
        try:
            from zoneinfo import ZoneInfo
            ist = ZoneInfo("Asia/Kolkata")
        except Exception:
            ist = timezone(timedelta(hours=5, minutes=30))
        agg = {}
        for entry in data["properties"]["timeseries"]:
            when = datetime.fromisoformat(entry["time"].replace("Z", "+00:00"))
            day = when.astimezone(ist).date()
            edata = entry.get("data") or {}
            nxt = edata.get("next_1_hours") or edata.get("next_6_hours") or {}
            details = nxt.get("details") or {}
            mm = details.get("precipitation_amount")
            if mm is None:
                continue
            row = agg.setdefault(day, {"mm": 0.0, "chance": None})
            row["mm"] += float(mm)
            chance = details.get("probability_of_precipitation")
            if chance is not None:
                row["chance"] = max(row["chance"] or 0, int(round(float(chance))))
        days = [{"label": _rain_day_label(day, lang), "mm": round(v["mm"], 1),
                 "chance": v["chance"]}
                for day, v in sorted(agg.items())[:7]]
        if not days:
            raise ValueError("met.no empty forecast")
        print("rain fallback met.no; open-meteo failed:", errors, flush=True)
        level, advice, total = _rain_advice(days, lang)
        return {"days": days, "total_mm": total, "level": level,
                "advice": advice, "source": "MET Norway"}
    except Exception as exc:
        errors.append(f"met.no: {type(exc).__name__} {exc}")
    # --- Source 3: wttr.in (3 days) ---
    try:
        data = _weather_get_json(f"https://wttr.in/{lat},{lon}?format=j1", timeout=8)
        days = []
        for row in (data.get("weather") or [])[:3]:
            day = date.fromisoformat(row["date"])
            mm = sum(float(h.get("precipMM") or 0) for h in row.get("hourly") or [])
            chances = [int(h.get("chanceofrain") or 0) for h in row.get("hourly") or []]
            days.append({"label": _rain_day_label(day, lang), "mm": round(mm, 1),
                         "chance": max(chances) if chances else None})
        if not days:
            raise ValueError("wttr.in empty forecast")
        print("rain fallback wttr.in; earlier failed:", errors, flush=True)
        level, advice, total = _rain_advice(days, lang)
        return {"days": days, "total_mm": total, "level": level,
                "advice": advice, "source": "wttr.in"}
    except Exception as exc:
        errors.append(f"wttr.in: {type(exc).__name__} {exc}")
    print("rain forecast all sources failed:", errors, flush=True)
    raise RuntimeError("all rain sources failed: " + "; ".join(errors))


@app.route("/rain-alert", methods=["POST"])
@login_required
def rain_alert_route():
    lang = get_lang(request.form)
    district = (request.form.get("rain_district") or "").strip()
    lat = lon = None
    for name, dlat, dlon in TN_DISTRICTS:
        if name == district:
            lat, lon = dlat, dlon
            break
    if lat is None:
        msg = ("District select pannunga rain alert paaka." if lang == "en"
               else "மழை எச்சரிக்கை பார்க்க மாவட்டத்தை தேர்வு செய்யுங்கள்.")
        return render_home(lang, rain_error=msg, rain_district=district)
    try:
        rain = fetch_rain_forecast(lat, lon, lang)
    except Exception:
        msg = ("Rain forecast ippo kidaikala. Konja neram kalichu try pannunga, "
               "illa IMD / local weather paathu mudivu pannunga." if lang == "en" else
               "மழை முன்னறிவிப்பு இப்போது கிடைக்கவில்லை. சிறிது நேரம் கழித்து "
               "முயற்சிக்கவும், அல்லது IMD / உள்ளூர் வானிலை பார்த்து முடிவு செய்யுங்கள்.")
        return render_home(lang, rain_error=msg, rain_district=district)
    rain["place"] = district
    return render_home(lang, rain=rain, rain_district=district)




# ---------- Expense tracker + Fertilizer shop locator (v18) ----------
EXPENSE_CATEGORIES = [
    ("seed", "Seed", "விதை", "🌱"),
    ("fertilizer", "Fertilizer", "உரம்", "🧪"),
    ("pesticide", "Pesticide / Medicine", "பூச்சி மருந்து", "🐛"),
    ("labour", "Labour", "கூலி", "👨‍🌾"),
    ("irrigation", "Irrigation / Water", "பாசனம் / நீர்", "💧"),
    ("transport", "Transport", "போக்குவரத்து", "🚜"),
    ("other", "Other", "மற்றவை", "🧾"),
]
_EXPENSE_LABEL = {key: (en, ta, emoji) for key, en, ta, emoji in EXPENSE_CATEGORIES}


def today_ist():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Kolkata")).date()
    except Exception:
        return datetime.now(timezone(timedelta(hours=5, minutes=30))).date()


def expense_summary(lang="en"):
    """Current user's expenses only: recent list, grand total, category totals."""
    empty = {"rows": [], "total": "0", "count": 0, "category_totals": []}
    user = current_user()
    if not user:
        return empty
    try:
        rows = (Expense.query.filter_by(user_id=user.id)
                .order_by(Expense.expense_date.desc(), Expense.id.desc())
                .limit(100).all())
        all_rows = Expense.query.filter_by(user_id=user.id).all()
    except Exception as exc:
        print(f"Expense summary failed: {exc}")
        db.session.rollback()
        return empty
    ta = (lang == "ta")
    cat_totals = {}
    for row in all_rows:
        cat_totals[row.category] = cat_totals.get(row.category, 0) + (row.amount or 0)
    category_totals = []
    for key, total in sorted(cat_totals.items(), key=lambda kv: -kv[1]):
        en, ta_label, emoji = _EXPENSE_LABEL.get(key, (key.title(), key, "🧾"))
        category_totals.append({"key": key, "label": ta_label if ta else en,
                                "emoji": emoji, "total": _money(total)})
    out_rows = []
    for row in rows:
        en, ta_label, emoji = _EXPENSE_LABEL.get(
            row.category, (row.category.title(), row.category, "🧾"))
        out_rows.append({
            "id": row.id,
            "date": row.expense_date.isoformat() if row.expense_date else "",
            "category": ta_label if ta else en, "emoji": emoji,
            "amount": _money(row.amount or 0), "note": row.note or "",
        })
    return {"rows": out_rows,
            "total": _money(sum(r.amount or 0 for r in all_rows)),
            "count": len(all_rows), "category_totals": category_totals}


@app.route("/expenses/add", methods=["POST"])
@login_required
def expense_add():
    lang = get_lang(request.form)
    ta = (lang == "ta")
    inputs = {"expense_date": (request.form.get("expense_date") or "").strip(),
              "category": (request.form.get("category") or "seed").strip().lower(),
              "amount": (request.form.get("amount") or "").strip(),
              "note": (request.form.get("note") or "").strip()[:200]}
    try:
        exp_date = date.fromisoformat(inputs["expense_date"])
        amount = float(inputs["amount"])
    except (ValueError, TypeError):
        msg = ("தேதி மற்றும் தொகையை சரியாக உள்ளிடுங்கள்." if ta else
               "Date and amount sariya enter pannunga.")
        return render_home(lang, expense_error=msg, expense_inputs=inputs)
    if inputs["category"] not in _EXPENSE_LABEL:
        inputs["category"] = "other"
    if not (0 < amount <= 10000000):
        msg = ("தொகை 0-ஐ விட அதிகமாக இருக்க வேண்டும்." if ta else
               "Amount 0 vida adhigama irukanum.")
        return render_home(lang, expense_error=msg, expense_inputs=inputs)
    db.session.add(Expense(user_id=current_user().id, expense_date=exp_date,
                           category=inputs["category"], amount=amount,
                           note=inputs["note"] or None))
    db.session.commit()
    msg = "✅ செலவு சேமிக்கப்பட்டது." if ta else "✅ Expense saved."
    return render_home(lang, expense_msg=msg)


@app.route("/expenses/<int:expense_id>/delete", methods=["POST"])
@login_required
def expense_delete(expense_id):
    lang = get_lang(request.form)
    ta = (lang == "ta")
    row = Expense.query.filter_by(id=expense_id, user_id=current_user().id).first()
    if row:
        db.session.delete(row)
        db.session.commit()
        msg = "🗑️ செலவு நீக்கப்பட்டது." if ta else "🗑️ Expense deleted."
        return render_home(lang, expense_msg=msg)
    msg = ("அந்த செலவு கிடைக்கவில்லை." if ta else "Andha expense kidaikala.")
    return render_home(lang, expense_error=msg)


# ---------- Crop monitor (v20) ----------
# General guidance only: crop_key -> (duration_days, water_every_days,
# fertilizer_day_offsets, check_every_days). Perennial crops use a
# 365-day yearly cycle, not full-yield age. Real dates change with
# variety, season, soil, rain and local practice.
CROP_MONITOR_PLAN = {
    "rice": (135, 3, (0, 21, 45, 65), 7),
    "maize": (100, 7, (0, 25, 45), 7),
    "chickpea": (105, 15, (0, 30), 10),
    "kidneybeans": (105, 10, (0, 25, 45), 10),
    "pigeonpeas": (165, 15, (0, 30, 60), 14),
    "mothbeans": (82, 15, (0, 25), 10),
    "mungbean": (67, 10, (0, 20), 7),
    "blackgram": (80, 10, (0, 20), 7),
    "lentil": (110, 15, (0, 30), 10),
    "pomegranate": (365, 7, (0, 60, 120, 180), 14),
    "banana": (375, 4, (30, 90, 150, 210, 270), 7),
    "mango": (365, 10, (0, 90, 180), 14),
    "grapes": (365, 7, (0, 60, 120, 180), 14),
    "watermelon": (90, 5, (0, 20, 40), 7),
    "muskmelon": (82, 5, (0, 20, 40), 7),
    "apple": (365, 10, (0, 90, 180), 14),
    "orange": (365, 10, (0, 90, 180), 14),
    "papaya": (315, 5, (30, 90, 150, 210), 7),
    "coconut": (365, 7, (0, 120, 240), 14),
    "cotton": (165, 10, (0, 30, 60, 90), 7),
    "jute": (135, 5, (0, 25, 45), 7),
    "coffee": (365, 10, (0, 90, 180), 14),
}


def _fmt_date(d):
    return d.strftime("%d %b %Y")


def _next_recurring(sowing, every, today, end):
    """Next date >= today on a sowing+every, +2*every... cycle, or None."""
    if every <= 0 or today > end:
        return None
    if today <= sowing:
        nxt = sowing + timedelta(days=every)
    else:
        elapsed = (today - sowing).days
        steps = (elapsed + every - 1) // every
        nxt = sowing + timedelta(days=max(steps, 1) * every)
    return nxt if nxt <= end else None


def _alert_status(d, today, lang):
    ta = (lang == "ta")
    delta = (d - today).days
    if delta < 0:
        return ("past", f"{-delta} " + ("நாள் முன்" if ta else "day(s) ago"))
    if delta == 0:
        return ("today", "இன்று!" if ta else "Today!")
    if delta == 1:
        return ("soon", "நாளை" if ta else "Tomorrow")
    return ("soon" if delta <= 7 else "upcoming",
            f"{delta} " + ("நாளில்" if ta else "day(s) left"))


def crop_monitor_plan(crop_key, sowing, today, lang="en"):
    """Alert dates for one sown crop. Pure function, unit-testable."""
    ta = (lang == "ta")
    duration, water_every, fert_offsets, check_every = CROP_MONITOR_PLAN.get(
        crop_key, (100, 7, (0, 30), 7))
    harvest = sowing + timedelta(days=duration)
    age = (today - sowing).days
    progress = 0 if age <= 0 else min(100, round(age * 100 / duration))
    next_water = _next_recurring(sowing, water_every, today, harvest)
    next_check = _next_recurring(sowing, check_every, today, harvest)
    fertilizers = []
    for offset in fert_offsets:
        d = sowing + timedelta(days=offset)
        status, label = _alert_status(d, today, lang)
        fertilizers.append({"day": offset, "date": _fmt_date(d),
                            "iso": d.isoformat(), "status": status,
                            "label": label})
    alerts = []
    for kind, emoji, en, ta_label, d in (
            ("water", "💧", "Water / irrigation check", "தண்ணீர் / பாசனம்", next_water),
            ("check", "🔍", "Crop check (pest / leaf / growth)",
             "பயிர் சோதனை (பூச்சி / இலை / வளர்ச்சி)", next_check),
            ("harvest", "🌾", "Harvest estimate", "அறுவடை மதிப்பீடு", harvest)):
        if d is not None:
            status, label = _alert_status(d, today, lang)
            alerts.append({"kind": kind, "emoji": emoji,
                           "title": ta_label if ta else en,
                           "date": _fmt_date(d), "iso": d.isoformat(),
                           "status": status, "label": label,
                           "days_left": (d - today).days})
    next_fert = next((f for f in fertilizers if f["status"] != "past"), None)
    if next_fert:
        alerts.append({"kind": "fertilizer", "emoji": "🧪",
                       "title": "உரம் இடுங்கள்" if ta else "Apply fertilizer",
                       "date": next_fert["date"], "iso": next_fert["iso"],
                       "status": next_fert["status"], "label": next_fert["label"],
                       "days_left": (date.fromisoformat(next_fert["iso"]) - today).days})
    alerts.sort(key=lambda a: a["iso"])
    upcoming = [a for a in alerts if a["days_left"] >= 0]
    return {
        "duration_days": duration, "water_every": water_every,
        "check_every": check_every, "age_days": max(age, 0),
        "progress": progress, "harvest_date": _fmt_date(harvest),
        "harvest_iso": harvest.isoformat(),
        "harvest_days_left": (harvest - today).days,
        "fertilizers": fertilizers, "alerts": alerts,
        "next_alert": upcoming[0] if upcoming else None,
        "due_today": [a for a in alerts if a["status"] == "today"],
        "due_soon": [a for a in upcoming if a["days_left"] <= 7],
    }


def crop_monitor_summary(lang="en"):
    """Current user's monitors only, with computed alert dates."""
    empty = {"rows": [], "count": 0, "today_alerts": [], "soon_alerts": []}
    user = current_user()
    if not user:
        return empty
    try:
        rows = (CropMonitor.query.filter_by(user_id=user.id)
                .order_by(CropMonitor.sowing_date.desc(), CropMonitor.id.desc())
                .limit(50).all())
    except Exception as exc:
        print(f"Crop monitor summary failed: {exc}")
        db.session.rollback()
        return empty
    ta = (lang == "ta")
    today = today_ist()
    out, today_alerts, soon_alerts = [], [], []
    for row in rows:
        info = CROP_DETAILS.get(row.crop_key, ("🌱", row.crop_key.title()))
        plan = crop_monitor_plan(row.crop_key, row.sowing_date, today, lang)
        name = info[1] if ta else row.crop_key.title()
        item = {"id": row.id, "crop_key": row.crop_key, "emoji": info[0],
                "crop": name, "note": row.note or "",
                "sowing_date": _fmt_date(row.sowing_date),
                "sowing_iso": row.sowing_date.isoformat(), **plan}
        out.append(item)
        for alert in plan["due_today"]:
            today_alerts.append({"crop": name, "emoji": info[0], **alert})
        for alert in plan["due_soon"]:
            if alert["status"] != "today":
                soon_alerts.append({"crop": name, "emoji": info[0], **alert})
    soon_alerts.sort(key=lambda a: a["iso"])
    return {"rows": out, "count": len(out),
            "today_alerts": today_alerts, "soon_alerts": soon_alerts[:10]}


@app.route("/crop-monitor/add", methods=["POST"])
@login_required
def crop_monitor_add():
    lang = get_lang(request.form)
    ta = (lang == "ta")
    inputs = {"monitor_crop": (request.form.get("monitor_crop") or "rice").strip().lower(),
              "sowing_date": (request.form.get("sowing_date") or "").strip(),
              "monitor_note": (request.form.get("monitor_note") or "").strip()[:100]}
    try:
        sowing = date.fromisoformat(inputs["sowing_date"])
    except (ValueError, TypeError):
        msg = ("விதைத்த தேதியை சரியாக தேர்வு செய்யுங்கள்." if ta else
               "Sowing date sariya select pannunga.")
        return render_home(lang, monitor_error=msg, monitor_inputs=inputs)
    if inputs["monitor_crop"] not in CROP_DETAILS:
        msg = ("பயிரை பட்டியலில் இருந்து தேர்வு செய்யுங்கள்." if ta else
               "Crop list-la irundhu select pannunga.")
        return render_home(lang, monitor_error=msg, monitor_inputs=inputs)
    today = today_ist()
    if sowing > today + timedelta(days=30) or sowing < today - timedelta(days=1825):
        msg = ("தேதி இன்றிலிருந்து 30 நாட்களுக்குள் அல்லது கடந்த 5 ஆண்டுகளுக்குள் இருக்க வேண்டும்."
               if ta else
               "Date innaiki irundhu 30 days-kulla, illa last 5 years-kulla irukanum.")
        return render_home(lang, monitor_error=msg, monitor_inputs=inputs)
    if CropMonitor.query.filter_by(user_id=current_user().id).count() >= 50:
        msg = ("அதிகபட்சம் 50 பயிர்கள் மட்டும். பழையதை நீக்குங்கள்." if ta else
               "Maximum 50 crops dhaan. Pazhasa delete pannunga.")
        return render_home(lang, monitor_error=msg, monitor_inputs=inputs)
    db.session.add(CropMonitor(user_id=current_user().id,
                               crop_key=inputs["monitor_crop"],
                               sowing_date=sowing,
                               note=inputs["monitor_note"] or None))
    db.session.commit()
    msg = ("✅ பயிர் கண்காணிப்பு சேமிக்கப்பட்டது. கீழே alert தேதிகளை பாருங்கள்."
           if ta else
           "✅ Crop monitor saved. Alert dates keela paarunga.")
    return render_home(lang, monitor_msg=msg)


@app.route("/crop-monitor/<int:monitor_id>/delete", methods=["POST"])
@login_required
def crop_monitor_delete(monitor_id):
    lang = get_lang(request.form)
    ta = (lang == "ta")
    row = CropMonitor.query.filter_by(
        id=monitor_id, user_id=current_user().id).first()
    if row:
        db.session.delete(row)
        db.session.commit()
        msg = "🗑️ பயிர் கண்காணிப்பு நீக்கப்பட்டது." if ta else "🗑️ Crop monitor deleted."
        return render_home(lang, monitor_msg=msg)
    msg = ("அந்த பயிர் கிடைக்கவில்லை." if ta else "Andha crop kidaikala.")
    return render_home(lang, monitor_error=msg)


def shop_search_links(place_label, query_place, lang="en"):
    """Google Maps search links only - no invented shop names/prices.

    The farmer sees real nearby shops, distance, ratings and directions
    in Google Maps itself.
    """
    ta = (lang == "ta")
    searches = [
        ("🧪", "உரக் கடைகள்" if ta else "Fertilizer shops",
         f"fertilizer shop near {query_place}"),
        ("🌾", "வேளாண் உள்ளீட்டு கடைகள்" if ta else "Agriculture input shops",
         f"agriculture input shop near {query_place}"),
        ("🌱", "விதை கடைகள்" if ta else "Seed shops",
         f"seed shop near {query_place}"),
        ("🐛", "பூச்சி மருந்து கடைகள்" if ta else "Pesticide shops",
         f"pesticide shop near {query_place}"),
    ]
    links = []
    for emoji, label, query in searches:
        url = ("https://www.google.com/maps/search/?api=1&query="
               + urllib.parse.quote(query))
        links.append({"emoji": emoji, "label": label, "url": url})
    return {"place": place_label, "links": links}


@app.route("/shop-locator", methods=["POST"])
@login_required
def shop_locator_route():
    lang = get_lang(request.form)
    ta = (lang == "ta")
    district = (request.form.get("shop_district") or "").strip()
    if district in {name for name, _lat, _lon in TN_DISTRICTS}:
        shop = shop_search_links(district, f"{district}, Tamil Nadu", lang)
        return render_home(lang, shop=shop, shop_district=district)
    try:
        lat = float(request.form.get("lat") or "")
        lon = float(request.form.get("lon") or "")
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("coords out of range")
    except ValueError:
        msg = ("மாவட்டத்தை தேர்வு செய்யுங்கள் அல்லது என் இருப்பிடம் பொத்தானை பயன்படுத்துங்கள்."
               if ta else
               "District select pannunga, illa My Location button use pannunga.")
        return render_home(lang, shop_error=msg, shop_district=district)
    place = "உங்கள் இருப்பிடம்" if ta else "Your location"
    shop = shop_search_links(place, f"{lat},{lon}", lang)
    return render_home(lang, shop=shop, shop_district="")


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



# --- Google Search Console + SEO (public, no login) ---
@app.route("/googleb847f4eec35d568c.html")
def google_site_verification():
    return Response("google-site-verification: googleb847f4eec35d568c.html",
                    mimetype="text/html")


@app.route("/robots.txt")
def robots_txt():
    body = ("User-agent: *\nAllow: /\n"
            f"Sitemap: {LIVE_URL}sitemap.xml\n")
    return Response(body, mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap_xml():
    urls = [LIVE_URL, LIVE_URL + "login", LIVE_URL + "register"]
    items = "".join(f"<url><loc>{u}</loc></url>" for u in urls)
    body = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            f"{items}</urlset>")
    return Response(body, mimetype="application/xml")


@app.route("/manifest.json")
def pwa_manifest():
    return send_from_directory(os.path.join(BASE_DIR, "static"), "manifest.json",
                               mimetype="application/manifest+json")


@app.route("/service-worker.js")
def pwa_service_worker():
    resp = send_from_directory(os.path.join(BASE_DIR, "static"), "service-worker.js",
                               mimetype="application/javascript")
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache"
    return resp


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
