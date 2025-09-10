.PHONY: setup train serve docker-build docker-run test

PYTHON := python3

setup:
	$(PYTHON) -m venv .venv && . .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

train:
	$(PYTHON) train.py

serve:
	$(PYTHON) -m uvicorn serve:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t cloudbees-mlops:latest .

docker-run:
	docker run -p 8000:8000 cloudbees-mlops:latest

test:
	pytest -q
