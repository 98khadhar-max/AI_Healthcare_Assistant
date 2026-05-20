# AI Healthcare Assistant

A Flask-based healthcare assistant with local symptom prediction, report OCR analysis, and optional Gemini GenAI support.

## Setup

1. Activate the virtual environment:
   - Windows PowerShell: `venv\Scripts\Activate.ps1`
   - Windows CMD: `venv\Scripts\activate.bat`

2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```

3. Set the GenAI API key (optional):
   ```powershell
   $env:GENAI_API_KEY = "your_api_key_here"
   ```

4. Run the app:
   ```bash
   python app.py
   ```

5. Open the browser at `http://127.0.0.1:5000`

## Test endpoints

Use `test_requests.py` to verify the `/predict` and `/chat` endpoints after the app starts.

## Deployment notes

### Local deployment

- Keep the virtual environment active.
- Use `python app.py` to run locally.
- Make sure Tesseract is installed and `pytesseract.pytesseract.tesseract_cmd` points to the correct executable.

### Cloud deployment

For a simple cloud deployment, use a platform like Render, Railway, or Fly.io.

- Add `requirements.txt` to the repo.
- Set the environment variable `GENAI_API_KEY` in the cloud service.
- Ensure the service uses `python app.py` or a similar startup command.
- If using a platform-specific `Procfile`, set:
  ```text
  web: python app.py
  ```

## Notes

- If Gemini is unavailable, the app uses local fallback logic.
- Report analysis works from uploaded report image text.
