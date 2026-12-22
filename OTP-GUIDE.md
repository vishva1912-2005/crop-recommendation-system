# 📱✉️ Mobile Number + Email OTP Guide (v4)

Vishva, v4-la register pandrapo **mobile number** kekkum, apram **email-ku 4-digit OTP** varum. OTP correct-aa potta dhaan account activate aagum, login panna mudiyum.

## Step 1: Gmail App Password create pannu
OTP email anuppa Gmail venum. Normal Gmail password work aagadhu, **App Password** venum.

1. Google account-la **2-Step Verification** on pannu (myaccount.google.com → Security)
2. **App passwords** page open pannu (myaccount.google.com/apppasswords)
3. App name: `Crop Recommendation` nu podu, **Create** click pannu
4. 16-digit password varum, copy pannu

⚠️ **Andha App Password-a yaarkittayum share pannadha, enakum anuppadha.** Adhu password maari.

## Step 2: Render-la SMTP settings podu
1. **render.com** → service `crop-recommendation-system` → **Environment**
2. **Add Environment Variable**:
   - Key: `SMTP_USER` — Value: un Gmail address
   - Key: `SMTP_PASS` — Value: copy panna 16-digit App Password (spaces illama)
3. **Save Changes**

Optional: `SMTP_HOST` (default smtp.gmail.com), `SMTP_PORT` (default 587), `SMTP_FROM`.
`DATABASE_URL` + `SECRET_KEY` pazhayadhu apdiye irukatum.
⚠️ `OTP_DEBUG` Render-la **podadha** — adhu local test-ku mattum.

## Step 3: GitHub-la v4 upload pannu
1. ZIP extract pannu, `deploy-app-v4` folder open pannu
2. GitHub repo → **Add file → Upload files**
3. Folder-ulla ella files-um podu. ⚠️ `templates` + `static` **folders-a apdiye drag pannu** (ulla files-a thaniya podadha, login page 500 error varum)
4. **Commit changes**

## Step 4: Deploy + test
1. Render auto-deploy, 2–5 min wait, **Live** varanum
2. Live link open pannu: https://crop-recommendation-system-enxi.onrender.com/
3. **Register** — peru, mobile (10-digit, 6-9 start), email, password
4. Email-la OTP varum (spam folder-um check pannu), 10 minutes-kulla podu
5. Login → Rice values test → History check

Demo account apdiye work aagum: `demo@demo.com` / `demo1234` (verified).

## Problem vandha
- **OTP varala**: SMTP_USER / SMTP_PASS correct-aa nu check pannu, App Password spaces remove pannu, spam folder paaru, Resend OTP click pannu
- **Wrong OTP**: 5 vaati thappa potta OTP cancel aagidum, Resend pannu
- **OTP expired**: 10 minutes mudinja Resend pannu
- **500 error**: Render Logs screenshot anuppu

## OTP 4-Digit Update
Indha version-la OTP **4-digit** dhaan varum. GitHub-la ella files-um upload pannu, `templates` + `static` folders-a apdiye drag pannu, Commit pannu. Render auto-deploy aagum.
