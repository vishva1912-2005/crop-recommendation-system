# Psycopg Fix Guide — Deploy Failed Solve Pannalam 🔧

## Enna problem?
Render logs-la `ModuleNotFoundError: No module named 'psycopg'` vandhuchu.
Neon link `postgresql://` la start aagum, SQLAlchemy adha psycopg (v3) driver-nu
nenachudhu, aana namma `requirements.txt`-la irukuradhu `psycopg2-binary`.
Indha fixed version-la `app.py` link-a `postgresql+psycopg2://` nu maathidum.

## Nee panna vendiyadhu (oru oru step)
1. Indha ZIP extract pannu, `deploy-app-v3-fixed` folder open pannu.
2. GitHub repo `crop-recommendation-system` open pannu.
3. **Add file → Upload files** click pannu.
4. `deploy-app-v3-fixed` folder-ulla **ella files + folders-um** drag panni podu.
   - ⚠️ Folder-a podadha, ulla files-a podu. `app.py` veliya theriyanum.
   - ⚠️ **`requirements.txt` kandippa replace aaganum** — adhula `psycopg2-binary`
     + `Flask-SQLAlchemy` iruku. Idhu dhaan mukkiyam.
5. Keela **Commit changes** green button click pannu.
6. Render thaanave redeploy pannum. **2–5 minutes** wait pannu.
7. Render → **Events** tab-la **Live** green varanum.
8. Live link open pannu: https://crop-recommendation-system-enxi.onrender.com/
   - **Login page** varanum 🔐
   - Demo account: `demo@demo.com` / `demo1234`
   - Illa pudhusa Register panni, Rice values (90, 42, 43, 20.9, 82, 6.5, 203)
     potu test pannu, History-la save aagudha nu paaru.

## Marubadiyum failed vandha
Render → **Logs** tab → kadaisi red lines screenshot anuppu.
Database link-a (DATABASE_URL) chat-la anuppadha — adhu password maari.
