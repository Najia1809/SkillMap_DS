import pandas as pd
import re
import pickle
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# ─── Load Data ────────────────────────────────────────────────────────────────
print("Loading non-tech dataset...")
df = pd.read_csv('non_tech_jobs_dataset.csv')

# clean title
df['title_clean'] = df['Title'].str.strip().str.lower()

# skills column — replace semicolons with spaces so tfidf treats each skill as a word
df['skills_text'] = df['Skills'].str.replace(';', ' ').str.lower()
df['skills_text'] = df['skills_text'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())

print(f"Dataset size  : {df.shape[0]} rows")
print(f"Unique titles : {df['title_clean'].nunique()}")

# ─── Encode ───────────────────────────────────────────────────────────────────
le = LabelEncoder()
df['label'] = le.fit_transform(df['title_clean'])

tfidf = TfidfVectorizer(max_features=500)
X = tfidf.fit_transform(df['skills_text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─── Train ────────────────────────────────────────────────────────────────────
print("\nTraining Random Forest...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"Accuracy : {accuracy_score(y_test, pred):.3f}")
print(f"F1-Score : {f1_score(y_test, pred, average='weighted'):.3f}")

# ─── Skills Lookup ────────────────────────────────────────────────────────────
skills_lookup = {}
for title in df['title_clean'].unique():
    all_skills = ' '.join(df[df['title_clean'] == title]['Skills'].tolist())
    # split by semicolon, strip spaces
    skill_list = [s.strip().lower() for s in all_skills.split(';') if s.strip()]
    top = Counter(skill_list).most_common(10)
    skills_lookup[title] = [s for s, _ in top]

# ─── Save ─────────────────────────────────────────────────────────────────────
with open('model_nontech.pkl',        'wb') as f: pickle.dump(model,         f)
with open('tfidf_nontech.pkl',        'wb') as f: pickle.dump(tfidf,         f)
with open('label_encoder_nontech.pkl','wb') as f: pickle.dump(le,            f)
with open('skills_lookup_nontech.pkl','wb') as f: pickle.dump(skills_lookup, f)

print("\nAll non-tech artifacts saved!")
print("Files: model_nontech.pkl, tfidf_nontech.pkl, label_encoder_nontech.pkl, skills_lookup_nontech.pkl")
