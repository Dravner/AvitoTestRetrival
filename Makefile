.PHONY: install test run validate clean

install:
	python3 -m pip install -r requirements-lock.txt

test:
	python3 -m pytest -q

run:
	python3 scripts/run_full_pipeline.py --config configs/pipeline_max_quality.yaml

validate:
	python3 scripts/validate_submission.py --config configs/final.yaml --submission-path answer.csv

clean:
	python3 scripts/clean_artifacts.py
