# CloudBees MLOps


- **Training**: `train.py` (Iris dataset) with metrics + artifact logging and simple versioning  
- **Serving**: `FastAPI` app in `serve.py` with `/predict`, `/healthz`, and Prometheus `/metrics`  
- **Reproducibility**: `setup.sh` virtualenv bootstrap, `requirements.txt`, `Dockerfile`  
- **Testing**:
  - **Unit/in-process** (no server needed) via `pytest` + FastAPI `TestClient`
  - **Live** check via `run_test.py` (hits a running server)
- **CI**: Minimal GitHub Actions workflow to train + build the image


## Explanation  
I implemented a lightweight end-to-end MLOps pipeline that trains a simple logistic regression model on the Iris dataset, logs metrics and artifacts, and then serves predictions through a FastAPI service. I chose this because it demonstrates the key building blocks—training, versioning, serving, observability, testing, and CI/CD—while keeping the codebase small and easy to understand.  

To run the code, first set up a virtual environment with `bash setup.sh` (or `make setup`), then train a model with `python train.py`. You can launch the API server with `python -m uvicorn serve:app --reload` and query endpoints like `/predict`, `/healthz`, and `/metrics`. For tests, run `make test` (in-process unit tests) or `make test-run` (live tests against a running server).  

Key assumptions and limitations: the demo uses the Iris dataset for speed and simplicity, MLflow defaults to a local file backend, and the API has no authentication/SSL. It is intended as a scaffold, not production-ready infrastructure.

## Reflection  
Using a coding assistant sped up boilerplate work like wiring up FastAPI routes, Prometheus metrics, and GitHub Actions CI. It saved time recalling small syntax details (e.g., MLflow logging, `uvicorn` CLI arguments). At times, it generated overly complex or irrelevant suggestions, like recommending advanced CI pipelines or unnecessary dependency pins, which I simplified. It was most useful for creating consistent API payloads, Dockerfile scaffolding, and test stubs. It was less helpful when I needed minimal solutions—the assistant tended to “over-engineer.” I also had to verify dependency versions and fix warnings manually, since assistants sometimes ignore library changes (e.g., Pydantic v2). Overall, it helped me move faster and cover more ground, but it worked best when I provided tight guidance and reviewed outputs critically.  

---

## Project layout

```
cloudbees-mlops/
├── Dockerfile
├── Makefile
├── README.md
├── requirements.txt
├── serve.py
├── setup.sh
├── train.py
├── models/
│   ├── model.pkl            # created by train.py
│   └── model_meta.json      # created by train.py
├── tests/
│   └── test_api.py          # in-process tests (no server required)
├── run_test.py              # live test; hits a running server
└── .github/
    └── workflows/
        └── ci.yml
```

---

## Quickstart

### 0) Prereqs
- Python 3.11+
- (optional) Docker

### 1) Setup environment
```bash
# macOS/Linux
bash setup.sh
# later, to reuse the env in a new shell:
source .venv/bin/activate
```

### 2) Train a model
```bash
python3 train.py
# -> writes models/model.pkl and models/model_meta.json
```

### 3) Serve the API
```bash
python3 -m uvicorn serve:app --host 0.0.0.0 --port 8000
```

### 4) Try it
```bash
# health
curl -s http://localhost:8000/healthz

# predict
curl -s -X POST http://localhost:8000/predict   -H 'content-type: application/json'   -d '{"rows": [[5.1,3.5,1.4,0.2],[6.1,2.8,4.7,1.2]]}'

# metrics (Prometheus)
curl -s http://localhost:8000/metrics | head
```

---

## Makefile targets

```bash
# create venv + install deps
make setup

# train locally
make train

# run the API (reload for dev)
make serve

# build & run Docker image
make docker-build
make docker-run

# run in-process tests (no server needed)
make test

# run a live test against a running server
make test-run
```

---

## Testing

### In-process (recommended for CI/local)
Uses FastAPI `TestClient`; starts the app in-process and trains automatically if artifacts are missing.

```bash
make test
# or:
python3 -m pytest -q
```

### Live smoke test
Requires the server to be running on `localhost:8000`.

```bash
# Terminal 1
python3 -m uvicorn serve:app --host 0.0.0.0 --port 8000

# Terminal 2
python3 run_test.py
# -> writes test_results_YYYYMMDDHHMMSS.json
```

---

## Docker

```bash
# build
docker build -t cloudbees-mlops:latest .

# run
docker run -p 8000:8000 cloudbees-mlops:latest

# test
curl -s http://localhost:8000/healthz
```

---

## Experiment tracking (optional)

`train.py` logs metrics/artifacts to **MLflow** (defaults to a local file backend). To view:

```bash
mlflow ui
# open http://127.0.0.1:5000
```

---

## Versioning

`train.py` stamps a model version in `models/model_meta.json` as:

```
YYYYMMDDHHMMSS-<gitsha>
```

- If not in a git repo, SHA is `unknown`.  
- To supply a SHA manually (e.g., in CI):

```bash
GIT_SHA=manual-123abc python3 train.py
```

---

## Endpoints

- `GET /healthz` → `{"ok": true, "version": "<stamp>"}`  
- `POST /predict`  
  Request body:
  ```json
  { "rows": [[5.1, 3.5, 1.4, 0.2]] }
  ```
  Response:
  ```json
  { "version": "<stamp>", "predictions": [0] }
  ```
- `GET /metrics` → Prometheus text format

---

## CI (GitHub Actions)

`/.github/workflows/ci.yml`:

- Checks out the repo
- Installs dependencies
- Runs `python train.py`
- Builds the Docker image

Extend to push images, cache deps, or run `pytest` as needed.

---
