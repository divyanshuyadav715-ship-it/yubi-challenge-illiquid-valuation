.PHONY: install train test benchmark serve ui loadtest run docker-build docker-run

PYTHON ?= python

install:
	$(PYTHON) -m pip install --no-cache-dir -r requirements.txt

train:
	$(PYTHON) -m src.models.train

test:
	$(PYTHON) -m pytest -v

benchmark:
	$(PYTHON) -m src.evaluation.run_pipeline

serve:
	$(PYTHON) -m uvicorn src.serving.app:app --host 0.0.0.0 --port 8000

ui:
	$(PYTHON) -m streamlit run src/ui/dashboard.py --server.port 8501

loadtest:
	$(PYTHON) -m locust -f scripts/locustfile.py --headless -u 100 -r 20 -t 30s --host http://127.0.0.1:8000

run:
	$(PYTHON) -m src.evaluation.run_pipeline

docker-build:
	docker build -t yubi-valuation .

docker-run:
	docker run --rm yubi-valuation
