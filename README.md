# 🌾 AI-Based Crop Recommendation System Using Machine Learning

AD3811 Project Work | Batch B01
Team: Antony Salmer A · Abijith B · Meedhun S · Vishva V
Supervisor: Dr. K. Ashiq Irphan, HOD AI&DS — Jeppiaar Engineering College

Farmer soil nutrients (N, P, K) + weather values (temperature, humidity, pH, rainfall)
input kudutha, system **Top 3 suitable crops confidence %-oda** recommend pannum.
Koodave NPK level vachu **fertilizer suggestion**-um kudukum.

---

## 📁 Folder Structure

```
flask-app/
├── app.py                    <- Flask web app (website code)
├── train_model.py            <- Model training code
├── Crop_recommendation.csv   <- Dataset (2,200 records, 22 crops)
├── model.pkl                 <- Train panna Random Forest model
├── scaler.pkl                <- MinMaxScaler
├── requirements.txt          <- Thevaiyana Python libraries
├── templates/
│   └── index.html            <- Web page design (HTML)
├── static/
│   └── style.css             <- Web page colour/design (CSS)
└── README.md                 <- Indha file
```

---

## 🚀 Eppadi Run Pannanum (3 Steps)

### Step 1: Libraries install pannunga
Terminal / Command Prompt-la indha folder-kulla poi:
```
pip install -r requirements.txt
```

### Step 2: Model train pannunga (first time mattum)
```
python train_model.py
```
Idhu 4 models-oda accuracy print panni, `model.pkl` + `scaler.pkl` save pannum.
(ZIP-la already train panna model iruku, so indha step skip pannalam.
Aana viva-ku training eppadi nu theriyanum-na oru vaati run panni paarunga.)

### Step 3: Website run pannunga
```
python app.py
```
Apram browser-la open pannunga:
```
http://127.0.0.1:5000
```

Stop panna terminal-la `Ctrl + C` press pannunga.

---

## 🧪 Test Values (Try Panni Paarunga)

| Crop | N | P | K | Temperature | Humidity | pH | Rainfall |
|------|---|---|---|-------------|----------|----|----------|
| 🌾 Rice | 90 | 42 | 43 | 20.9 | 82 | 6.5 | 203 |
| 🍌 Banana | 100 | 82 | 50 | 27.4 | 80 | 6.0 | 105 |
| ☁️ Cotton | 118 | 46 | 20 | 24.0 | 80 | 6.9 | 80 |
| 🥥 Coconut | 22 | 17 | 31 | 27.4 | 95 | 5.9 | 176 |

Rice values potta Top-1 result **Rice** varanum.

---

## 📊 Model Results

Dataset: 2,200 records, 22 crops, ovvoru crop-kum 100 samples (balanced),
missing values illa. Train/Test split = 80/20 (1,760 / 440 records).

| Model | Accuracy |
|-------|----------|
| **Random Forest** ✅ | **99.55%** |
| Naive Bayes | 99.55% |
| SVM | 98.64% |
| Decision Tree | 97.95% |

Random Forest select panna reason: highest accuracy + `predict_proba` vachu
Top-3 confidence % kudukalam + overfitting kammi.

---

## 🎓 Viva-la Ovvoru File-um Eppadi Explain Pannanum

- **Crop_recommendation.csv** — "Idhu dhaan enga dataset sir. 2,200 records,
  22 crops, 7 input features, 1 target label. Kaggle-la irundhu eduthom."
- **train_model.py** — "Dataset load panni, 80/20 split panni, MinMaxScaler
  vachu scale panni, 4 models train panni compare pandrom. Best model
  Random Forest-a joblib vachu model.pkl-aa save pandrom."
- **model.pkl / scaler.pkl** — "Train panna model-a file-aa save panna dhaan
  pickle file. Website ovvoru vaati train panna thevai illa, direct-aa load pannidum."
- **app.py** — "Idhu Flask backend sir. Farmer form-la values kudutha,
  validation check panni, scaler vachu scale panni, model predict_proba vachu
  Top-3 crops confidence-oda result page-la kaatum. NPK level vachu fertilizer
  suggestion-um rule-based-aa kudukum."
- **templates/index.html** — "Website-oda front page. Input form, result cards,
  confidence bars, sample test values table ellame indha file-la iruku."
- **static/style.css** — "Page-oda colour, design, mobile-la paaka responsive
  layout ellam CSS file-la iruku. Green agriculture theme use pannirukom."
- **requirements.txt** — "Project run panna thevaiyana libraries list.
  `pip install -r requirements.txt` potta ellame install aagidum."

### Panel kekkalam nu expect panna kelvigal
- **"Yen Random Forest?"** — Neraya decision trees-oda majority vote, so
  overfitting kammi, accuracy adhigam (99.55%), Top-3 probability kudukalam.
- **"Scaling yen thevai?"** — Rainfall 200 range, pH 6 range — values scale
  vera vera. MinMaxScaler ella values-ayum 0–1 range-ku kondu varum.
  (Random Forest-ku scaling kattayam illa, aana SVM maari models-ku thevai,
  so common pipeline-aa vechirukom.)
- **"99.55% overfitting-aa?"** — Illa sir, test set separate 440 records-la
  evaluate pannom, train data-la illa. Dataset balanced, crops clear-aa
  separate aagura features iruku, adhanala high accuracy.
- **"Fertilizer suggestion eppadi?"** — Adhu ML illa sir, rule-based:
  NPK low/medium/high nu paathu Urea/DAP/MOP guidance kudukum.

---

## ⚠️ Note
Fertilizer suggestion oru general advisory dhaan. Real farming decision-ku
soil test report + agriculture officer advice dhaan final.

## v3 — Login + Database
Register/Login/Logout + per-user History. Permanent storage: Neon PostgreSQL
via `DATABASE_URL` env on Render (+ `SECRET_KEY`). Local fallback: SQLite `app.db`.
Demo account: demo@demo.com / demo1234. Full Tanglish steps: `DATABASE-GUIDE.md`.
