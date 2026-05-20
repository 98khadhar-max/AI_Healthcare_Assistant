import requests

BASE = 'http://127.0.0.1:5000'

# Test /predict
predict_data = {'fever':'1','cough':'0','headache':'1','vomiting':'0','fatigue':'1'}
try:
    r = requests.post(BASE + '/predict', data=predict_data, timeout=10)
    print('/predict status', r.status_code)
    print('/predict snippet', r.text[:300])
except Exception as e:
    print('predict error', e)

# Test /chat
chat_data = {'user_question': 'I have a sore throat and slight fever, what could it be?'}
try:
    r = requests.post(BASE + '/chat', data=chat_data, timeout=10)
    print('/chat status', r.status_code)
    print('/chat snippet', r.text[:300])
except Exception as e:
    print('chat error', e)
