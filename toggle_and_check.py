import requests
import json
BASE='http://127.0.0.1:5000'
try:
    r = requests.post(BASE + '/toggle_genai', timeout=5)
    print('toggle status', r.status_code)
except Exception as e:
    print('toggle error', e)

# check config file
try:
    with open('genai_config.json','r', encoding='utf-8') as f:
        cfg = json.load(f)
    print('genai_config.json:', cfg)
except Exception as e:
    print('read config error', e)

# fetch index page
try:
    r = requests.get(BASE + '/', timeout=5)
    txt = r.text
    print('index status', r.status_code)
    if 'AI features disabled' in txt:
        print('Banner: AI features disabled present')
    else:
        print('Banner not present')
    if 'Disable AI' in txt:
        print('Button shows: Disable AI')
    elif 'Enable AI' in txt:
        print('Button shows: Enable AI')
    else:
        print('Button label not found')
except Exception as e:
    print('index fetch error', e)
