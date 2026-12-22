# Crop App v2 Update Guide (Tanglish)

Pudhu features:
1. **Tamil / English toggle** — mela right side-la English | தமிழ் button
2. **Crop details card** — Tamil peru, season, water thevai, duration, tip (22 crops)
3. **PDF report download** — result vandhadhum button varum (PDF English-la irukum)

## GitHub-la update pandradhu

1. Browser-la **github.com** open panni login pannu
2. Un repo **`crop-recommendation-system`** open pannu
3. **Add file → Upload files** click pannu
4. Indha ZIP extract panni, `deploy-app-v2` folder-ulla irukura **ella files + folders-um** drag panni podu
   - `app.py`, `model.pkl`, `scaler.pkl`, `requirements.txt`, `Procfile`, `render.yaml`
   - `templates` folder, `static` folder, matha files ellame
   - ⚠️ Folder-a podadha, folder-ulla files-a podu
5. Keela **Commit changes** click pannu
   - Pazhaya files replace aagum, adhu dhaan venum ✅

## Render auto-deploy

- Commit pannina **Render thaanave pudhu version deploy pannum**, nee edhuvum panna venaam
- **2-5 minutes** wait pannu
- Apram live link refresh pannu: https://crop-recommendation-system-enxi.onrender.com/
- Pudhu features theriyala na, konjam wait panni marubadiyum refresh pannu (free plan slow)

## Test pannu

1. Mela **தமிழ்** click pannu — labels Tamil-la maarum
2. Rice values podu: N=90, P=42, K=43, Temp=20.9, Humidity=82, pH=6.5, Rainfall=203
3. Result-la **Rice (நெல்)** + crop details card varanum
4. **PDF அறிக்கையைப் பதிவிறக்கு** button click panna PDF download aaganum

Problem vandha screenshot anuppu, step-by-step help pandren.
