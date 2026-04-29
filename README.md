# SkillMap — AI-Powered Job Skill Predictor

> Enter any job role and instantly discover the skills you need — whether you're in Tech or Non-Tech!

---

## About The Project

SkillMap is an AI-powered web application built using **Python**, **Flask**, and **Machine Learning**. It predicts the required skills for any job role entered by the user. The system is divided into two domains:

- 💻 **Tech & IT** — Software, Data Science, AI/ML, Cloud, DevOps, Web Development
- 🧬 **Non-Tech** — Healthcare, Finance, Law, Education, Engineering, Fashion, Marketing

This project applies **NLP techniques** including text preprocessing, keyword extraction, TF-IDF vectorization, and Random Forest classification to predict skills accurately.

---

## 🚀 Features

- 🔍 Predict skills for any job role instantly
- 💻 Separate sections for Tech and Non-Tech fields
- 📂 Browse jobs by field using dropdown menus
- ⚡ Auto-fill job input by clicking any job from dropdown
- 🎨 Clean and modern dark-themed UI
- 🔁 Direct skills lookup for known roles (faster results)
- 📱 Responsive design for all screen sizes

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| Machine Learning | Scikit-learn (Random Forest) |
| NLP | TF-IDF Vectorizer, Regex |
| Data Handling | Pandas |
| Model Storage | Pickle |

---

## 📁 Project Structure

```
SkillMap/
│
├── templates/
│   ├── index.html          # Landing page (Hero + Choose section)
│   ├── tech.html           # Tech skill predictor page
│   └── nontech.html        # Non-Tech skill predictor page
│
├── app.py                  # Flask backend — all routes & prediction logic
├── train_model.py          # Tech model training script
├── train_model_nontech.py  # Non-Tech model training script
│
├── linkdin_Job_data.csv        # Tech jobs dataset (LinkedIn)
├── non_tech_jobs_dataset.csv   # Non-Tech jobs dataset (custom built)
│
├── model.pkl               # Trained Tech Random Forest model
├── tfidf.pkl               # Tech TF-IDF vectorizer
├── label_encoder.pkl       # Tech label encoder
├── skills_lookup.pkl       # Tech skills lookup dictionary
│
├── model_nontech.pkl               # Trained Non-Tech model
├── tfidf_nontech.pkl               # Non-Tech TF-IDF vectorizer
├── label_encoder_nontech.pkl       # Non-Tech label encoder
├── skills_lookup_nontech.pkl       # Non-Tech skills lookup dictionary
│
└── requirements.txt        # Python dependencies
```

---

## 📊 Dataset Information

### Tech Dataset

- **Source:** LinkedIn Job Postings
- **Content:** Job titles + full job descriptions
- **Preprocessing:** Normalized titles, extracted skill keywords using regex, filtered roles with 30+ samples
- **Unique Roles:** 37 Tech job roles

### Non-Tech Dataset

- **Source:** Custom built dataset
- **Rows:** 2000
- **Columns:** JobID, Field, Title, ExperienceLevel, YearsOfExperience, Skills
- **Fields Covered:** Healthcare, Finance, Law, Education, Civil Engineering, Mechanical Engineering, Electrical Engineering, Fashion & Design, Marketing & HR, Architecture
- **Unique Roles:** 57 Non-Tech job roles

---

## 🧠 How It Works

```
User enters Job Role
        ↓
Flask receives POST request
        ↓
Check skills_lookup dictionary (direct match?)
        ↓
YES → Return skills directly ✅
        ↓
NO → TF-IDF vectorize the input
        ↓
Random Forest model predicts job category
        ↓
Return top skills for predicted role
        ↓
Frontend displays animated skill tags 🎯
```

---

## ⚙️ NLP Pipeline

1. **Text Preprocessing** — Lowercase, remove special characters, normalize job titles
2. **Keyword Extraction** — Extract skill keywords from job descriptions using Regex
3. **Feature Extraction** — Convert skill text to numerical vectors using TF-IDF (500 features)
4. **Classification** — Random Forest predicts the job role category
5. **Skills Lookup** — Top 10 most frequent skills returned per role

---

## 🔧 Installation & Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the models

```bash
# Train Tech model
python train_model.py

# Train Non-Tech model
python train_model_nontech.py
```

### 3. Run the Flask app

```bash
python app.py
```

### 4. Open in browser

```
http://127.0.0.1:5001
```

---

## 📦 Requirements

```
flask
pandas
scikit-learn
```

---

## 🌐 Pages & Routes

| Route | Page | Description |
|---|---|---|
| `/` | index.html | Landing page with hero and domain selection |
| `/tech` | tech.html | Tech skill predictor with field dropdowns |
| `/nontech` | nontech.html | Non-Tech skill predictor with field dropdowns |
| `/predict` | — | POST API — Tech skill prediction |
| `/predict_nontech` | — | POST API — Non-Tech skill prediction |

---

## 📈 Model Performance

| Model | Algorithm | Accuracy | F1 Score |
|---|---|---|---|
| Tech Model | Random Forest (100 trees) | ~78% | ~0.77 |
| Non-Tech Model | Random Forest (100 trees) | High | High |

---

## 🔮 Future Improvements

- Add resume analyzer — upload CV and get skill gap analysis
- Deploy on cloud (AWS / Heroku / Render)
- Use BERT for deeper NLP understanding
- Add more real-world non-tech datasets
- User login and skill history tracking
- Skill gap comparison — current skills vs required skills

---

## 👩‍💻 Developed By

- **Najia Khan**
- **Amna Afzal**
- **Rameen Fatima**
- **Fahad Shabhir**
- **Ishmal Nadeem**
- **Syed Mustafa Raza Zaidi**
- **Amna Afzal**

---

## License

This project is for educational purposes.
