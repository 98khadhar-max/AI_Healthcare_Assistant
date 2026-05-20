from google import genai
from google.genai.errors import ClientError
import logging
import pytesseract
from PIL import Image
import os
import re
from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

# Gemini Setup
# Logging setup
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    handlers=[
        logging.FileHandler('logs/app.log', encoding='utf-8'),
        logging.StreamHandler()
    ],
    format='%(asctime)s %(levelname)s:%(name)s:%(message)s'
)
genai_logger = logging.getLogger('genai')
genai_logger.setLevel(logging.WARNING)
genai_handler = logging.FileHandler('logs/genai.log', encoding='utf-8')
genai_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s:%(name)s:%(message)s'))
genai_logger.addHandler(genai_handler)

# Load Gemini/GenAI API key from environment to avoid hard-coding secrets
api_key = os.getenv('GENAI_API_KEY')
if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None
    logging.warning('GENAI_API_KEY not set. Gemini features are disabled.')


def generate_local_medical_response(user_question):
    lower_question = user_question.lower()
    if 'fever' in lower_question or 'temperature' in lower_question:
        cause = 'This may be a sign of an infection or viral illness.'
        precautions = 'Rest, drink plenty of fluids, and monitor your temperature.'
        medicines = 'Use paracetamol or ibuprofen only as directed.'
        consult = 'See a doctor if fever stays high longer than 2 days or worsens.'
    elif 'headache' in lower_question or 'migraine' in lower_question:
        cause = 'Headaches can come from stress, dehydration, or sinus issues.'
        precautions = 'Hydrate, rest in a quiet dark room, and avoid screen strain.'
        medicines = 'Try a mild pain reliever and relaxation techniques.'
        consult = 'If headaches are severe, frequent, or accompanied by vision changes, consult a doctor.'
    elif 'cough' in lower_question or 'cold' in lower_question:
        cause = 'A cough is often caused by a cold, flu, or respiratory irritation.'
        precautions = 'Stay hydrated, use warm steam, and avoid irritants like smoke.'
        medicines = 'Use throat lozenges or a mild cough suppressant if needed.'
        consult = 'Consult a healthcare provider if cough lasts more than a week or becomes severe.'
    else:
        cause = 'This may be a common mild illness or irritation.'
        precautions = 'Rest, drink fluids, and watch your symptoms closely.'
        medicines = 'Try simple over-the-counter remedies and avoid strenuous activity.'
        consult = 'Seek medical advice if symptoms worsen or do not improve.'

    return (
        f"Possible cause: {cause}\n"
        f"Basic precautions: {precautions}\n"
        f"Simple medicines: {medicines}\n"
        f"When to consult doctor: {consult}"
    )


def extract_numeric_value(text, keys):
    for key in keys:
        pattern = rf"{key}\s*(?:[:=]|is|=)?\s*([0-9]+(?:\.[0-9]+)?)"
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def report_flag(value, low, high, low_msg, normal_msg, high_msg):
    if value is None:
        return None
    if value < low:
        return low_msg
    if value > high:
        return high_msg
    return normal_msg


def generate_report_analysis(text):
    normalized = text.lower()
    rows = []
    notes = []
    recommendations = []
    follow_up = []

    def add_row(parameter, value, range_text, status):
        rows.append({
            'parameter': parameter,
            'value': value,
            'reference_range': range_text,
            'status': status,
        })

    hb = extract_numeric_value(normalized, ['hemoglobin', 'haemoglobin', 'hgb', 'hb'])
    if hb is not None:
        add_row('Hemoglobin', f'{hb} g/dL', '11.0 – 15.5 g/dL', report_flag(hb, 11.0, 15.5,
                                                                   'Low hemoglobin suggesting anemia or iron deficiency.',
                                                                   'Hemoglobin is within the normal range.',
                                                                   'High hemoglobin may indicate dehydration or other causes.'))
        if hb < 11.0:
            recommendations.append('Increase iron-rich foods and consult a doctor for anemia evaluation.')

    platelet = extract_numeric_value(normalized, ['platelet count', 'platelets'])
    if platelet is not None:
        add_row('Platelet count', f'{platelet:,} /µL', '150,000 – 450,000 /µL', report_flag(platelet, 150000, 450000,
                                                                                             'Platelet count is low; this may increase bleeding risk.',
                                                                                             'Platelet count is within the normal range.',
                                                                                             'Platelet count is high; monitor for clotting issues.'))
        if platelet < 150000:
            recommendations.append('Discuss low platelet count with a healthcare provider and avoid injury.')

    wbc = extract_numeric_value(normalized, ['wbc', 'white blood cell', 'leucocyte', 'leukocyte'])
    if wbc is not None:
        add_row('White blood cell count', f'{wbc} x10^3/µL', '4.0 – 11.0 x10^3/µL', report_flag(wbc, 4.0, 11.0,
                                                                                          'WBC is low; immune function may be reduced.',
                                                                                          'WBC is within the normal range.',
                                                                                          'WBC is high; this may suggest infection or inflammation.'))
        if wbc > 11.0:
            recommendations.append('Investigate infection or inflammation with your healthcare provider.')

    fasting_glucose = extract_numeric_value(normalized, ['fasting blood sugar', 'fasting glucose', 'fbs'])
    if fasting_glucose is not None:
        add_row('Fasting blood sugar', f'{fasting_glucose} mg/dL', '70 – 99 mg/dL', report_flag(fasting_glucose, 70.0, 99.0,
                                                                                                     'Fasting sugar is low; watch for dizziness and eat balanced meals.',
                                                                                                     'Fasting sugar is within the normal range.',
                                                                                                     'Fasting sugar is high; monitor carbohydrate intake and consult a doctor.'))
        if fasting_glucose > 99.0:
            recommendations.append('Consider dietary adjustments and repeat testing for blood sugar control.')

    pp_glucose = extract_numeric_value(normalized, ['pp blood sugar', 'postprandial', 'pp glucose'])
    if pp_glucose is not None:
        add_row('Postprandial glucose', f'{pp_glucose} mg/dL', '70 – 140 mg/dL', report_flag(pp_glucose, 70.0, 140.0,
                                                                                             'Postprandial glucose is low.',
                                                                                             'Postprandial glucose is within the normal range.',
                                                                                             'Postprandial glucose is high; this may suggest impaired glucose tolerance.'))
        if pp_glucose > 140.0:
            recommendations.append('Implement dietary changes and follow up with medical advice for glucose management.')

    cholesterol = extract_numeric_value(normalized, ['cholesterol'])
    if cholesterol is not None:
        add_row('Cholesterol', f'{cholesterol} mg/dL', '125 – 200 mg/dL', report_flag(cholesterol, 125.0, 200.0,
                                                                                             'Total cholesterol is low.',
                                                                                             'Total cholesterol is within the recommended range.',
                                                                                             'Total cholesterol is high; reduce saturated fat intake.'))
        if cholesterol > 200.0:
            recommendations.append('Reduce dietary cholesterol and consult your doctor about heart health.')

    uric_acid = extract_numeric_value(normalized, ['uric acid'])
    if uric_acid is not None:
        add_row('Uric acid', f'{uric_acid} mg/dL', '3.5 – 7.0 mg/dL', report_flag(uric_acid, 3.5, 7.0,
                                                                                         'Uric acid is low.',
                                                                                         'Uric acid is within normal limits.',
                                                                                         'Uric acid is elevated; limit purine-rich foods.'))
        if uric_acid > 7.0:
            recommendations.append('Reduce red meat and alcohol intake and consult a doctor for gout risk.')

    if 'hemoglobin 15' in normalized or 'haemoglobin 15' in normalized:
        notes.append('Hemoglobin level looks normal, which is a positive sign.')

    if 'platelet count 300000' in normalized:
        notes.append('Healthy platelet count is noted.')

    if 'platelet count 100000' in normalized:
        notes.append('Low platelet count detected; medical attention is advised.')

    if 'fever' in normalized or 'temperature' in normalized:
        notes.append('Symptoms of fever or infection are present.')

    if 'wbc' in normalized or 'leucocyte' in normalized:
        recommendations.append('Follow up on white blood cell findings with additional tests if needed.')

    if not rows:
        notes.append('No numeric lab values were detected in the report text.')
        recommendations.append('Provide a clearer lab report or consult a medical professional for precise analysis.')

    if not recommendations:
        recommendations.append('Maintain hydration, follow a balanced diet, and consult a healthcare professional for personalized advice.')

    follow_up.append('If any abnormal values persist, seek medical advice promptly.')
    follow_up.append('Bring this report to a doctor for a complete clinical review.')

    return {
        'rows': rows,
        'notes': notes,
        'recommendations': recommendations,
        'follow_up': follow_up,
        'no_values': not bool(rows),
    }


app = Flask(__name__)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@app.context_processor
def inject_genai_status():
    # Read manual toggle from config file
    cfg_path = 'genai_config.json'
    manual_enabled = True
    try:
        import json
        if os.path.exists(cfg_path):
            with open(cfg_path, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                manual_enabled = bool(cfg.get('enabled', True))
    except Exception:
        manual_enabled = True

    genai_available = client is not None
    effective = genai_available and manual_enabled
    return dict(genai_enabled=effective, genai_manual_enabled=manual_enabled, genai_available=genai_available)


@app.route('/toggle_genai', methods=['POST'])
def toggle_genai():
    import json
    cfg_path = 'genai_config.json'
    manual_enabled = True
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                manual_enabled = bool(cfg.get('enabled', True))
        except Exception:
            manual_enabled = True

    manual_enabled = not manual_enabled
    try:
        with open(cfg_path, 'w', encoding='utf-8') as f:
            json.dump({'enabled': manual_enabled}, f)
    except Exception as e:
        logging.exception('Failed to write genai config')

    return (render_template('index.html'))

# Load trained model
model = pickle.load(open('model/disease_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    fever = int(request.form['fever'])
    cough = int(request.form['cough'])
    headache = int(request.form['headache'])
    vomiting = int(request.form['vomiting'])
    fatigue = int(request.form['fatigue'])

    features = pd.DataFrame(
        [[fever, cough, headache, vomiting, fatigue]],
        columns=['fever', 'cough', 'headache', 'vomiting', 'fatigue']
    )

    prediction = model.predict(features)[0]

    # Gemini AI Analysis (optional)
    ai_advice = None
    advice_mode = 'Gemini AI'
    use_local_advice = False
    if client is None:
        use_local_advice = True
        advice_mode = 'Local assistant'
    else:
        prompt = f"""
        Patient Symptoms:
        Fever: {fever}
        Cough: {cough}
        Headache: {headache}
        Vomiting: {vomiting}
        Fatigue: {fatigue}

        ML Model Prediction: {prediction}

        Provide:
        1. Disease explanation
        2. Severity
        3. Precautions
        4. Recommended food
        5. Simple medicines
        6. When to consult doctor
        """
        try:
            gemini_response = client.models.generate_content(contents=prompt, model="gemini-2.0-flash")
            ai_advice = getattr(gemini_response, 'text', str(gemini_response))
        except ClientError as e:
            genai_logger.exception('GenAI ClientError')
            use_local_advice = True
            advice_mode = 'Local assistant'
        except Exception as e:
            genai_logger.exception('GenAI error')
            use_local_advice = True
            advice_mode = 'Local assistant'

    if use_local_advice:
        ai_advice = generate_local_medical_response(f"Fever: {fever}, Cough: {cough}, Headache: {headache}, Vomiting: {vomiting}, Fatigue: {fatigue}")

    # predict_proba expects the same input shape as predict
    try:
        confidence = round(max(model.predict_proba(features)[0]) * 100, 2)
    except Exception:
        confidence = None

    # Severity and advice
    severity = ""
    advice = ""

    if prediction == "Cold":
        severity = "Minor"
        advice = "Take rest, drink warm fluids, and monitor symptoms."

    elif prediction == "Flu":
        severity = "Moderate"
        advice = "Take proper rest and medications."

    elif prediction == "Dengue":
        severity = "Serious"
        advice = "Consult a doctor immediately and stay hydrated."

    elif prediction == "Malaria":
        severity = "Critical"
        advice = "Seek urgent medical attention."

    else:
        severity = "Moderate"
        advice = "Consult doctor for proper diagnosis."

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        severity=severity,
        advice=advice,
        ai_advice=ai_advice,
        ai_mode=advice_mode
    )
@app.route('/upload_report', methods=['POST'])
def upload_report():

    file = request.files['report_file']

    filepath = os.path.join('uploads', file.filename)

    file.save(filepath)

    # Read image
    img = Image.open(filepath)

    # Extract text
    text = pytesseract.image_to_string(img)

    analysis = generate_report_analysis(text)
    report_mode = 'Local report analyzer'

    return render_template(
        'index.html',
        report_analysis=analysis,
        report_mode=report_mode
    )
    
    
    
@app.route('/chat', methods=['POST'])
def chat():

    user_question = request.form['user_question']

    prompt = f"""
    You are an AI medical assistant.

    User question:
    {user_question}

    Give:
    1. Possible cause
    2. Basic precautions
    3. Simple medicines
    4. When to consult doctor

    Keep answer short and clear.
    """

    chatbot_response = None
    chat_mode = 'Gemini AI'
    use_local_response = False

    if client is None:
        use_local_response = True
        chat_mode = 'Local assistant'
    else:
        try:
            response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
            chatbot_response = getattr(response, 'text', str(response))
        except ClientError as e:
            genai_logger.exception('GenAI ClientError')
            use_local_response = True
            chat_mode = 'Local assistant'
        except Exception as e:
            genai_logger.exception('GenAI error')
            use_local_response = True
            chat_mode = 'Local assistant'

    if use_local_response:
        chatbot_response = generate_local_medical_response(user_question)

    return render_template(
        'index.html',
        chatbot_response=chatbot_response,
        chat_mode=chat_mode
    )


if __name__ == '__main__':
    app.run(debug=True)
