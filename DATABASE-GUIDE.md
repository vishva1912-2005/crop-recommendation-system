# Login + Permanent Database Guide (v3) — Tanglish

Vishva, v3-la **Register / Login / Logout / History** iruku. Data permanent-aa
save aaga **Neon free PostgreSQL database** connect pannanum. Steps oru oru dhaan pannu.

**Demo account (panel demo-ku):** `demo@demo.com` / `demo1234`
Website first run aagum podhu indha account thaanave create aagidum.

---

## Step 1: Neon database create pannu (free)
1. Browser-la **neon.tech** open pannu
2. **Sign up** → **Continue with GitHub** click pannu, permission **Authorize** pannu
3. **Create project** varum — peru `crop-recommendation` podu, **Create** click pannu
4. Page-la **Connection string** nu oru periya link varum, example:
   `postgresql://user:password@ep-xxxx.aws.neon.tech/neondb?sslmode=require`
5. Andha link-a **Copy** pannu

> ⚠️ **MUKKIYAM:** Indha link password maari. **Yaarkittayum share pannadha,
> enakku (Jolly-kum) anuppadha, GitHub-layum podadha.** Render-la mattum podanum.

## Step 2: Render-la DATABASE_URL podu
1. **render.com** login pannu → un service **`crop-recommendation-system`** click pannu
2. Left side **Environment** click pannu
3. **Add Environment Variable** click pannu:
   - **Key:** `DATABASE_URL`
   - **Value:** Neon-la copy panna connection link-a paste pannu
4. Marubadiyum **Add Environment Variable**:
   - **Key:** `SECRET_KEY`
   - **Value:** unakku pidicha oru periya secret text podu, example:
     `vishva-crop-project-2026-secret-xyz` (vera yaarkum theriya koodadhu)
5. **Save Changes** click pannu — Render thaanave restart/deploy pannum

## Step 3: GitHub-la v3 files upload pannu
1. v3 ZIP extract pannu, **`deploy-app-v3`** folder open pannu
2. GitHub repo **`crop-recommendation-system`** open pannu
3. **Add file → Upload files** click pannu
4. Folder-ulla **ella files + folders-um** drag panni podu
   (folder-a podadha, ulla files-a podu; `templates` + `static` folder-um podu)
5. **Commit changes** click pannu — pazhaya files replace aagum, adhu dhaan venum

## Step 4: Deploy wait panni test pannu
1. Render auto-deploy pannum, **2–5 minutes** wait pannu
2. Render page-la **Live** green-la varanum
3. Live link open pannu: https://crop-recommendation-system-enxi.onrender.com/
4. **Login page** varanum — first **Register** panni un account create pannu
5. Rice values podu (90, 42, 43, 20.9, 82, 6.5, 203) → **Rice** result varanum
6. **My History** click pannu — un result save aagirukanum ✅
7. **Logout** panni marubadiyum **Login** pannu — History apdiye irukanum
   (idhu dhaan permanent database proof — website restart aanaalum data pogadhu)

## Common errors
- **Login page varala, pazhaya page dhaan varudhu:** Deploy innum mudiyala,
  Render-la **Live** vandhadhum refresh pannu (Ctrl + Shift + R).
- **Deploy failed:** Render **Logs**-la error paaru, screenshot anuppu.
  Perumbaalum `DATABASE_URL` link copy pandrapo miss aagirukum — Step 2 check pannu.
- **Register panna "already registered":** Andha email already iruku, Login pannu.
- **First load slow (50 sec):** Free plan sleep, normal dhaan.
- **DATABASE_URL podala na:** Website work aagum, aana data temporary
  (restart-la reset aagum). Permanent venumna Step 1–2 kandippa pannanum.

## Viva-la ketta sollu
> "User accounts and prediction history are stored in a PostgreSQL database
> hosted on Neon. Passwords are hashed, not stored as plain text. The Flask
> app connects using the DATABASE_URL environment variable on Render."
