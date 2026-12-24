# Mobile + 4-digit PIN v8 Guide (Tanglish)

## Enna maariruku
- **Login:** Mobile Number + **4-digit PIN** (email + password illa)
- **Register:** Name, Mobile, Email, 4-digit PIN — **OTP illa, direct login** aagidum
- **Forgot PIN:** Registered email-ku 4-digit OTP varum (Brevo), pudhu PIN set pannalam
- **Demo login:** Mobile `9876543210` / PIN `1234`
- Pazhaya users (email + password): oru thadava **Forgot PIN** la email OTP vachu PIN set pannanum, apram mobile + PIN login.
- Register OTP varama stuck aana pazhaya account: adhe email + mobile vachu marubadiyum register panna direct login aagidum.

## GitHub upload (flatten aagama)
1. Repo **root**-la `app.py` upload → Commit changes
2. Repo-la **`templates` folder-kulla** poitu Add file → Upload files → `auth.html`, `index.html`, `history.html` → Commit
3. Repo-la **`static` folder-kulla** poitu `style.css` upload → Commit
4. Render auto-deploy 2–5 min, live link refresh pannu

## Brevo note (Forgot PIN OTP-ku mattum)
- Render Environment-la `BREVO_API_KEY` + `BREVO_SENDER_EMAIL` irukanum.
- API key Brevo **Settings → SMTP & API → API Keys** la create pannanum (MCP key illa), Transactional email = **All**.
- ⚠️ API key yaarukkum anuppadha, chat-layum podadha.
- Brevo key thappa irundhaalum register/login work aagum; Forgot PIN OTP mattum varadhu.
