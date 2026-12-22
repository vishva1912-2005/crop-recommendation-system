# Brevo HTTPS OTP v7 — Tanglish Guide

## Enna problem?
Render Free plan-la Gmail SMTP ports (25, 465, 587) block. Adhanala OTP email pogala.
v7-la OTP **Brevo HTTPS API** (port 443) vazhiya pogum. Free plan: oru naalaiku 300 email.

## Step 1: Brevo account
1. https://www.brevo.com open panni **Sign up free** pannu (un Gmail use pannu).
2. Email-la varra confirmation link click panni account activate pannu.

## Step 2: Sender verify
1. Brevo-la **Settings → Senders, Domains & Dedicated IPs → Senders** po.
2. **Add a sender** → peru + un Gmail podu.
3. Un Gmail-ku confirmation email varum, link click pannu. Sender verified aaganum.

## Step 3: API key
1. Brevo-la **Settings → SMTP & API → API Keys** po.
2. **Generate a new API key** → peru `crop` → Create.
3. Key copy pannu. ⚠️ **Enakku / yaarkum anuppadha, chat-la podadha.**

## Step 4: Render-la podu
Render → `crop-recommendation-system` → **Environment** → Edit / Add:
- `BREVO_API_KEY` = Brevo API key
- `BREVO_SENDER_EMAIL` = verify panna un Gmail
- (optional) `BREVO_SENDER_NAME` = `Smart Crop AI`

Save pannu. Pazhaya `SMTP_USER` / `SMTP_PASS` ippo thevai illa, irundhaalum problem illa.

## Step 5: GitHub upload
1. ZIP extract pannu, `deploy-app-v7` folder open pannu.
2. GitHub repo root-la **Add file → Upload files** → `app.py` podu (root-la dhaan) → **Commit**.
3. `templates` folder-kulla poitu 3 files (`auth.html`, `index.html`, `history.html`) podu → **Commit**.
4. `static` folder-kulla poitu `style.css` podu → **Commit**.
⚠️ Templates/static files-a root-la podadha, folder-kulla irundhu upload pannu.

## Step 6: Test
1. Render **Live** aana apram live link open pannu.
2. **Forgot password?** → un email → **Send Reset OTP**.
3. Inbox / spam-la **4-digit OTP** varanum ✅
4. Register panni pudhu account OTP-um test pannu.

OTP varala na: Brevo sender verified-aa, Render-la rendu variable correct-aa, Brevo dashboard-la email log enna soludhu nu check pannu.
⚠️ API key, OTP — chat-la anuppadha.
