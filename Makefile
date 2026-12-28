.PHONY: install-dev test lint download features baselines tcn evaluate export serve

PYTHON ?= python

install-dev:
	$(PYTHON) -m pip install -e ".[lgbm,serve,dev]"

lint:
	ruff check src scripts tests deployment
	mypy src/fin_forecast

test:
	pytest

download:
	$(PYTHON) scripts/download_data.py --config configs/base.yaml

features:
	$(PYTHON) scripts/build_features.py --config configs/base.yaml

baselines:
	$(PYTHON) scripts/train.py --config configs/base.yaml --model zero
	$(PYTHON) scripts/train.py --config configs/base.yaml --model ridge
	$(PYTHON) scripts/train.py --config configs/base.yaml --model lgbm

tcn:
	$(PYTHON) scripts/train.py --config configs/base.yaml --model tcn

evaluate:
	$(PYTHON) scripts/evaluate.py --config configs/base.yaml --models zero ridge lgbm tcn

export:
	$(PYTHON) scripts/export_onnx.py --config configs/base.yaml

serve:
	uvicorn deployment.api.app:app --host 0.0.0.0 --port 8000
