# OpenRouter Prompt Routing System

Production-oriented starter project for an AI-based prompt routing service.

## Requirements

- Python 3.10+

## Project Structure

- `data/`: training data and exports
- `models/`: persisted routing artifacts (e.g., trained classifier)
- `src/`: application code (Python package: `prompt_router`)
- `notebooks/`: analysis and experiments

## Setup (Windows PowerShell)

1. Create a virtual environment:

```powershell
python -m venv .venv
```

2. Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run the API server

In PowerShell, make sure `src/` is on `PYTHONPATH`, then start `uvicorn`:

```powershell
$env:PYTHONPATH = "src"
uvicorn prompt_router.service:app --reload --port 8000
```

Health check:

```powershell
curl http://127.0.0.1:8000/healthz
```

Routing request:

```powershell
curl -X POST http://127.0.0.1:8000/route `
  -H "Content-Type: application/json" `
  -d "{\"prompt\":\"Write a SQL query to find top customers.\" ,\"top_k\":3}"
```

## Training (optional)

The included router supports training a lightweight text classifier and saving artifacts to `models/`.

If you later add training scripts, prefer:

- `data/` for datasets
- `models/` for outputs

## Notes

- If trained artifacts are not present, the service falls back to a small keyword-based router so the API remains usable.
