# Automatic Image & Video Anonymization Platform

INPT academic project. Finds faces, license plates and sensitive text in pictures and videos,
hides them according to a versioned policy, checks its own output with an independent model,
and blocks the release until a person reviews anything uncertain.

**What it achieves, measured** ([model cards](docs/MODEL_CARDS.md)): 82.6% of the faces of
WIDER FACE test images fully hidden (95.6% of those of 50 pixels or more), 96.7% of license
plates, 99% of the sensitive values of synthetic documents. **It does not reach the 98% target
for faces and plates, and it was never tested on Moroccan plates.** A person must check results
before any publication.

## Install

Linux or macOS, Python 3.11 or later, Node 22, FFmpeg.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -c requirements-dev.lock -e '.[dev,nlp]'
python scripts/download_models.py          # 147 MB, checked with SHA-256
(cd frontend && npm ci && npm run build)
python -m app.manage create-user admin --role admin
uvicorn --factory app.main:create_app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. API documentation: <http://127.0.0.1:8000/docs>.

With Docker and TLS:

```bash
echo "ANON_STORAGE_KEY=$(python -m app.manage generate-key)" > .env
docker compose up --build -d
docker compose exec app python -m app.manage create-user admin --role admin
```

Then <https://localhost:8443>. Caddy uses a local certificate; give it a domain name for a public
one.

## Use

| Role | Can |
|---|---|
| user | upload, review and download their own files |
| reviewer | as user, plus review the results of others that need it |
| admin | accounts, audit log, policy versions; no access to pictures |

Command line, without accounts, for a file or a whole folder:

```bash
anonymize photos/ outputs/ --face pixelation --license-plate black_box
```

Script access to the API:

```bash
TOKEN=$(curl -s localhost:8000/api/v1/auth/login -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"..."}' | jq -r .token)
curl -H "Authorization: Bearer $TOKEN" --data-binary @video.mp4 localhost:8000/api/v1/jobs
```

## Configure

- [`config/policies/default.yaml`](config/policies/default.yaml): methods, thresholds, margins,
  text patterns, video and validation settings. Administrators create new versions from the
  interface; each result records the version and hash used.
- [`.env.example`](.env.example): storage key, retention, limits, accounts, models.

## Check

```bash
ANON_REQUIRE_MODELS=1 pytest --cov=app       # 170 tests: unit, API, video, real models
ruff check . && mypy && bandit -c pyproject.toml -r backend/app mlops scripts
```

Evaluation and quality gate: see [mlops/README.md](mlops/README.md).

## Documentation

| Document | Content |
|---|---|
| [Project analysis](docs/PROJECT_ANALYSIS.md) | Starting point, gaps, risks |
| [Architecture](docs/ARCHITECTURE.md) | Modules, data flow, video, access rules |
| [Technical decisions](docs/TECHNICAL_DECISIONS.md) | Choices, alternatives, limitations |
| [Model cards](docs/MODEL_CARDS.md) | Measured results and limits of each model |
| [Threat model](docs/THREAT_MODEL.md) | STRIDE and privacy risks |
| [Roadmap](docs/IMPLEMENTATION_ROADMAP.md) | Phases, what was delivered, what remains |
