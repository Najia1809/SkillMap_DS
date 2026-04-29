from flask import Flask, render_template, request, jsonify
import pickle
import re

app = Flask(__name__)

# ─── Load TECH Artifacts ──────────────────────────────────────────────────────
with open('model.pkl',         'rb') as f: tech_model         = pickle.load(f)
with open('tfidf.pkl',         'rb') as f: tech_tfidf         = pickle.load(f)
with open('label_encoder.pkl', 'rb') as f: tech_le            = pickle.load(f)
with open('skills_lookup.pkl', 'rb') as f: tech_skills_lookup = pickle.load(f)

# ─── Load NON-TECH Artifacts ──────────────────────────────────────────────────
with open('model_nontech.pkl',         'rb') as f: nt_model         = pickle.load(f)
with open('tfidf_nontech.pkl',         'rb') as f: nt_tfidf         = pickle.load(f)
with open('label_encoder_nontech.pkl', 'rb') as f: nt_le            = pickle.load(f)
with open('skills_lookup_nontech.pkl', 'rb') as f: nt_skills_lookup = pickle.load(f)

# ─── Tech Skill Keywords ──────────────────────────────────────────────────────
TECH_SKILLS = [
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

def extract_tech_skills(text):
    text = text.lower()
    found = [s for s in TECH_SKILLS if re.search(r'\b' + re.escape(s) + r'\b', text)]
    return ' '.join(found) if found else text

def extract_nontech_skills(text):
    return re.sub(r'\s+', ' ', text.lower()).strip()

# ─── Page Routes ──────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/tech')
def tech():
    return render_template('tech.html')

@app.route('/nontech')
def nontech():
    return render_template('nontech.html')

# ─── API Routes ───────────────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    job_role = request.form.get('job_role', '').strip()
    if not job_role:
        return jsonify({'error': 'Please enter a job role.'})

    job_lower = job_role.lower()
    matched_key = None
    for key in tech_skills_lookup:
        if job_lower in key or key in job_lower:
            matched_key = key
            break

    if matched_key:
        skills    = tech_skills_lookup[matched_key]
        job_label = matched_key.title()
    else:
        skill_text = extract_tech_skills(job_role)
        vec        = tech_tfidf.transform([skill_text])
        pred       = tech_model.predict(vec)[0]
        job_label  = tech_le.inverse_transform([pred])[0].title()
        skills     = tech_skills_lookup.get(tech_le.inverse_transform([pred])[0], [])

    return jsonify({'job_role': job_label, 'skills': skills})


@app.route('/predict_nontech', methods=['POST'])
def predict_nontech():
    job_role = request.form.get('job_role', '').strip()
    if not job_role:
        return jsonify({'error': 'Please enter a job role.'})

    job_lower = job_role.lower()
    matched_key = None
    for key in nt_skills_lookup:
        if job_lower in key or key in job_lower:
            matched_key = key
            break

    if matched_key:
        skills    = nt_skills_lookup[matched_key]
        job_label = matched_key.title()
    else:
        skill_text = extract_nontech_skills(job_role)
        vec        = nt_tfidf.transform([skill_text])
        pred       = nt_model.predict(vec)[0]
        job_label  = nt_le.inverse_transform([pred])[0].title()
        skills     = nt_skills_lookup.get(nt_le.inverse_transform([pred])[0], [])

    return jsonify({'job_role': job_label, 'skills': skills})


if __name__ == '__main__':
    app.run(debug=True)
