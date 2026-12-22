# Crop Recommendation System — Online Deploy Guide (Tanglish)

Indha guide follow panna, website internet-la varum. Phone-la Wi-Fi illama, eppo venumnaalum link open panni use pannalam. Laptop off-la irundhaalum website work aagum.

---

## Step 1: GitHub-la pudhu repository create pannu

1. **github.com** open panni login pannu.
2. Mela right side **+** click panni **New repository** select pannu.
3. Repository name: `crop-recommendation-system`
4. **Public** select pannu.
5. "Add a README file" tick pannaadha (empty-aa vechu).
6. **Create repository** click pannu.

## Step 2: Files ellame upload pannu

1. Repository page-la **uploading an existing file** link click pannu.
2. Indha `deploy-app` folder-ulla irukura **ella files-um** drag panni podu:
   - `app.py`, `train_model.py`
   - `model.pkl`, `scaler.pkl` ← **mukkiyam, idhu illana website work aagadhu**
   - `Crop_recommendation.csv`
   - `requirements.txt`, `Procfile`, `render.yaml`
   - `templates` folder, `static` folder
   - `README.md`, `DEPLOY-GUIDE.md`
3. Keela **Commit changes** click pannu.

> Note: Folder drag panna mudiyala na, first files upload pannu, apram `templates/index.html` and `static/style.css` separate-aa upload pannu. GitHub-la file peru type pandra edathula `templates/index.html` nu type panna folder automatic-aa create aagum.

## Step 3: Render-la deploy pannu

1. **render.com** open pannu → **Get Started** → **GitHub** vachu sign up / login pannu.
2. **New +** click panni **Web Service** select pannu.
3. Un `crop-recommendation-system` repository select panni **Connect** click pannu.
4. Settings ipdi vechu:
   - **Name:** crop-recommendation-system
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
   - **Instance Type / Plan:** **Free**
5. **Create Web Service** click pannu.
6. 3–5 minutes wait pannu. "Your service is live" nu varum.
7. Mela oru link varum, example: `https://crop-recommendation-system.onrender.com`

## Step 4: Phone-la open pannu

1. Andha link-a phone Chrome-la open pannu. Internet mattum venum, Wi-Fi thevai illa.
2. Rice test values podu: N=90, P=42, K=43, Temp=20.9, Humidity=82, pH=6.5, Rainfall=203 → **Rice** result varanum.
3. App maari vechuka: Chrome menu (3 dots) → **Add to Home screen**. Phone-la app icon vandhudum.

---

## Common errors

- **First time open panna slow-aa iruku:** Free plan-la website thoongidum (sleep). First load 50 seconds varaikkum aagalam. Apram fast-aa varum. Idhu normal dhaan.
- **Build failed:** `requirements.txt` upload aagiruka nu check pannu. Build Command correct-aa nu paaru.
- **Website open aagudhu, result varala / error:** `model.pkl` and `scaler.pkl` upload aagiruka nu GitHub-la check pannu.
- **404 / page not found:** Start Command `gunicorn app:app` correct-aa nu check pannu.
- **Deploy aagala, red error:** Render-la **Logs** tab open panni last lines paaru. Andha error text-a copy panni enakku anuppu, solve pandren.

## Nyabagam vechuko

- Code maathina, GitHub-la file update panna Render automatic-aa marubadiyum deploy pannum.
- Link-a yaarukku venumnaalum share pannalam — team, guide, panel ellarukum.
- GitHub password / token yaarukum kudukaadha.
