.PHONY: clean install run run-dqn run-visual

VENV ?= .venv
BASE_PYTHON ?= python3.13
PYTHON ?= $(VENV)/bin/python

clean:
	find . -type d \( -name "__pycache__" -o -name ".pytest_cache" -o -name "*.egg-info" -o -name "build" -o -name "dist" \) -prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete

install:
	$(BASE_PYTHON) -m venv --clear $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e .

run:
	$(PYTHON) -m pong

run-mem:
	$(PYTHON) -m pong --agent memory

run-dqn:
	$(PYTHON) -m pong --agent dqn --episodes 10000 --max-steps 5000

run-visual:
	$(PYTHON) -m pong --agent random --render-mode human --frame-delay 0.01
