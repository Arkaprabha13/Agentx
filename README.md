# EURON Project

Production-ready multi-agent legal intelligence backend built with FastAPI and LangGraph.

This repository contains the AgentX application under `agentx/`, along with helper scripts and project-level config files.

## What is included

- Multi-agent orchestration for legal workflows (contract review, risk, compliance, redlining, cross-referencing)
- FastAPI API server and static frontend
- Supabase/Postgres persistence and auth integration
- Test suite (unit, integration, and API tests)

## Repository structure

```text
EURON_PROJECT/
|- agentx/                 # Main application package
|  |- main.py              # FastAPI app entrypoint
|  |- agents/              # Agent implementations
|  |- core/                # Orchestration, config, persistence
|  |- models/              # Pydantic schemas
|  |- static/              # Frontend assets
|  |- tests/               # Test suite
|  |- requirements.txt     # Runtime/test dependencies
|- pyproject.toml          # Pytest and project settings
|- open_router.py          # Utility script
|- test_script.py          # Utility script
```

## Prerequisites

- Python 3.10+
- Git
- A Groq API key
- Supabase/Postgres credentials (for full persistence features)

## Local setup (Windows PowerShell)

```powershell
cd d:\EURON_PROJECT
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r .\agentx\requirements.txt
```

## Environment configuration

Create `agentx/.env` with the environment variables your deployment needs.

Minimum example:

```env
GROQ_API_KEY=your_groq_api_key
```

Commonly used additional variables:

- `SUPABASE_URL`
- `SUPABASE_ANON_KEY`
- `SUPABASE_SERVICE_ROLE_KEY`
- `SUPABASE_POSTGRES_DSN`
- `PORT`

## Run the app

From the repository root:

```powershell
cd d:\EURON_PROJECT
.\.venv\Scripts\Activate.ps1
python -m agentx.main
```

Then open:

- `http://localhost:8000` (app)
- `http://localhost:8000/docs` (Swagger)
- `http://localhost:8000/health` (health check)

## Run tests

```powershell
cd d:\EURON_PROJECT
.\.venv\Scripts\Activate.ps1
python -m pytest agentx/tests -v
```

## GitHub push checklist

1. Initialize git (if needed):

```powershell
cd d:\EURON_PROJECT
git init
```

2. Confirm ignored files are excluded (`.env`, caches, venv, etc.):

```powershell
git status
```

3. Stage and commit:

```powershell
git add .
git commit -m "Initial project commit"
```

4. Add your GitHub remote and push:

```powershell
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

## Notes

- The root `.gitignore` is configured to keep secrets and local development artifacts out of Git.
- If you want to keep VS Code workspace settings in source control, create `./.vscode/settings.json`.
- For deeper architecture and API details, see `agentx/README.md`.
