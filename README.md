Student Marks Predictor (Flask)

This small Flask app loads a pre-trained model (joblib .pkl) and exposes a single web form at `/` and a `/predict` POST endpoint.

Quick start (PowerShell)

1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Ensure your model is available. By default the app looks for `student_mark_predictor.pkl` next to `app.py`.
If your model is elsewhere, set the `MODEL_PATH` environment variable first (example):

```powershell
$env:MODEL_PATH = 'C:\full\path\to\student_mark_predictor.pkl'
```

4. Run the app

```powershell
python .\app.py
```

5. Open in your browser

http://127.0.0.1:5000

Health check

The app exposes a simple health endpoint:

http://127.0.0.1:5000/health

It returns JSON-like status showing whether the model loaded.

Notes

- The Flask built-in server is for development only. Use a WSGI server (Waitress, Gunicorn on Linux) for production.
- If you see scikit-learn unpickle warnings, consider re-saving the model with the scikit-learn version used in production, or pin the environment to the training version.
