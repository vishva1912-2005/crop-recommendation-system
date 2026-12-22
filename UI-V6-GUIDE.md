# Professional UI v6 — Upload Guide (Tanglish)

Vishva, idhu **design mattum** pudhusu. Login, register mobile + 4-digit Email OTP,
Forgot Password, History, Tamil, PDF, Neon database — ellame pazhaya maariye work aagum.
`app.py` change pannala.

## Pudhu design-la enna iruku?
- Green gradient hero + Smart Crop AI logo + sticky header
- Stats chips: 2,200 records · 22 crops · 99.55% accuracy
- Cards, shadows, rounded corners, input icons
- Result-la periya crop card + confidence bars + Top-3 cards
- Footer-la team + supervisor + dataset details
- Mobile responsive + button loading animation

## ⚠️ Upload pandra correct vazhi (root-la poda koodadhu!)

### Step 1 — Templates (3 files)
1. GitHub repo open pannu → **`templates` folder** click pannu
2. Andha folder-kulla irundhu **Add file → Upload files**
3. ZIP extract panna `deploy-app-v6/templates/` kulla irukura 3 files podu:
   - `auth.html`
   - `index.html`
   - `history.html`
4. **Commit changes**

### Step 2 — Style (1 file)
1. GitHub repo → **`static` folder** click pannu
2. Andha folder-kulla irundhu **Add file → Upload files**
3. `deploy-app-v6/static/style.css` podu
4. **Commit changes**

### Step 3 — Check
1. Render auto-deploy, 2–5 min wait pannu
2. Live link open pannu: https://crop-recommendation-system-enxi.onrender.com/
3. Login page-la green hero + logo theriyanum
4. Demo login: `demo@demo.com` / `demo1234`
5. Rice values podu: N=90, P=42, K=43, Temp=20.9, Humidity=82, pH=6.5, Rainfall=203
6. Result card + confidence bar theriyanum

## Mukkiyam
- Files-a repo **root-la podadha** — `templates` / `static` folder-kulla dhaan podanum.
- `app.py`, `model.pkl` ellam thodadha, avai already correct.
- OTP varala na Render-la `SMTP_USER` + `SMTP_PASS` iruka nu check pannu.
  App Password yaarkittayum share pannadha.
