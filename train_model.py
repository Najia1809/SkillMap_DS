import pandas as pd
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ─── Skill Keywords ───────────────────────────────────────────────────────────
SKILLS = [
    'python','java','sql','r','scala','c++','javascript','typescript','golang',
    'php','ruby','swift','kotlin','tensorflow','pytorch','keras','scikit-learn',
    'pandas','numpy','matplotlib','seaborn','opencv','spark','hadoop','hive',
    'kafka','airflow','dbt','snowflake','databricks','aws','azure','gcp',
    'docker','kubernetes','git','linux','bash','machine learning','deep learning',
    'nlp','computer vision','data analysis','data visualization','excel',
    'power bi','tableau','looker','qlik','react','angular','vue','node',
    'flask','django','spring','fastapi','mysql','postgresql','mongodb','redis',
    'elasticsearch','oracle','sql server','selenium','cypress','junit','pytest',
    'jenkins','jira','agile','scrum','salesforce','sap','blockchain','solidity',
    'ethereum','communication','problem solving','teamwork','analytical','leadership'
]

# ─── Helper Functions ─────────────────────────────────────────────────────────
def normalize_job(title):
    if pd.isna(title):
        return None
    title = title.lower()
    title = re.sub(r'[-–|,/].*', '', title)
    title = re.sub(r'\(.*?\)', '', title)
    title = re.sub(r'\d+', '', title)
    title = re.sub(r'remote|wfh|urgent|immediate|fresher|senior|junior|lead|sr\.|jr\.', '', title)
    title = re.sub(r'\s+', ' ', title).strip()
    return title

def extract_skills(text):
    if pd.isna(text):
        return ''
    text = text.lower()
    found = [s for s in SKILLS if re.search(r'\b' + re.escape(s) + r'\b', text)]
    return ' '.join(found)

# ─── Load & Preprocess ────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv('linkdin_Job_data.csv')
df['job_clean'] = df['job'].apply(normalize_job)
df['skills']    = df['job_details'].apply(extract_skills)

# Keep job roles with at least 30 samples
top_jobs = df['job_clean'].value_counts()
top_jobs = top_jobs[top_jobs >= 30].index
df = df[df['job_clean'].isin(top_jobs) & (df['skills'] != '')]

print(f"Dataset size : {df.shape[0]} rows")
print(f"Unique roles : {df['job_clean'].nunique()}")

# ─── Encode ───────────────────────────────────────────────────────────────────
le   = LabelEncoder()
df['label'] = le.fit_transform(df['job_clean'])

tfidf = TfidfVectorizer(max_features=500)
X = tfidf.fit_transform(df['skills'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─── Train Random Forest ──────────────────────────────────────────────────────
print("\nTraining Random Forest...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"Accuracy : {accuracy_score(y_test, pred):.3f}")
print(f"F1-Score : {f1_score(y_test, pred, average='weighted'):.3f}")

# ─── Build Skills Lookup per Job Role ────────────────────────────────────────
# For each job role, collect all skills mentioned and return top ones
skills_lookup = {}
for job in df['job_clean'].unique():
    all_skills_text = ' '.join(df[df['job_clean'] == job]['skills'].tolist())
    skill_list = all_skills_text.split()
    from collections import Counter
    top = Counter(skill_list).most_common(10)
    skills_lookup[job] = [s.replace('-', ' ') for s, _ in top]

# ─── Save Artifacts ───────────────────────────────────────────────────────────
with open('model.pkl',         'wb') as f: pickle.dump(model,         f)
with open('tfidf.pkl',         'wb') as f: pickle.dump(tfidf,         f)
with open('label_encoder.pkl', 'wb') as f: pickle.dump(le,            f)
with open('skills_lookup.pkl', 'wb') as f: pickle.dump(skills_lookup, f)

print("\nModel and artifacts saved successfully!")
print("Files: model.pkl, tfidf.pkl, label_encoder.pkl, skills_lookup.pkl")
