# 🔑 Forgot Password OTP Guide (v5)

Vishva, v5-la farmer password marandha **Forgot password?** click panni, registered email podanum. Email-ku **4-digit OTP** varum. OTP + pudhu password potta password change aagidum.

## Features
- Login page-la **Forgot password?** link
- Registered email-ku 4-digit reset OTP
- OTP validity: **10 minutes**
- 5 vaati wrong OTP potta andha OTP cancel, Resend pannanum
- Pudhu password rendu vaati type pannanum, minimum 6 characters
- Tamil / English rendu language-layum work aagum
- Mobile register OTP, login, history, Tamil toggle, crop details, PDF ellame apdiye iruku

## Upload steps
1. `crop-app-v5.zip` extract pannu, `deploy-app-v5` folder open pannu.
2. GitHub repo → **Add file → Upload files**.
3. Folder-ulla ella files-um upload pannu.
4. ⚠️ `templates` + `static` **folders-a apdiye drag pannu**. Ulla irukura HTML/CSS files-a thaniya root-la podadha; apdi potta login page error varalam.
5. **Commit changes** click pannu.
6. Render auto-deploy aagum. 2–5 minutes wait panni **Live** varudha nu paaru.

## SMTP reminder
Forgot-password OTP email anuppa Render-la indha settings irukanum:
- `SMTP_USER` = un Gmail address
- `SMTP_PASS` = Gmail **App Password**

⚠️ App Password-a yaarkittayum share pannadha, chat-layum anuppadha. Render Environment-laye podu.
⚠️ `OTP_DEBUG` Render-la podadha. Adhu local test-ku mattum.
`DATABASE_URL` + `SECRET_KEY` pazhayadhu apdiye irukatum.

## Test steps
1. Live link open pannu: https://crop-recommendation-system-enxi.onrender.com/
2. Login page-la **Forgot password?** click pannu.
3. Register panna email podu → **Send Reset OTP**.
4. Email inbox / spam folder-la 4-digit OTP paaru.
5. OTP + pudhu password + confirm password podu → **Reset Password**.
6. Pazhaya password work aaga koodadhu. Pudhu password vachu login aaganum.
7. Rice values potu result + History check pannu.

Demo account: `demo@demo.com` / `demo1234`

## Problem vandha
- **OTP varala:** spam folder, `SMTP_USER`, `SMTP_PASS` check pannu; Resend OTP click pannu.
- **Wrong OTP:** email-la vandha latest 4-digit OTP podu.
- **OTP expired:** 10 minutes mudinja Resend OTP pannu.
- **500 error:** Render Logs screenshot anuppu.
