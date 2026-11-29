.PHONY: help setup setup-vla pull-policy download-models run start dev dev-backend dev-frontend test build audit-oss

BACKEND_DIR := backend
FRONTEND_DIR := frontend
VLA_DIR := vla-runtime
BACKEND_PY := $(BACKEND_DIR)/.venv/bin/python
VLA_PY := $(VLA_DIR)/.venv/bin/python
PORT ?= 8178
BACKEND_PORT ?= 8179
FRONTEND_PORT ?= 8178

help:
	@echo "alice-sorting-factory — Cyber Sorting Factory (System 2 + Self-Contained System 1 VLA)"
	@echo ""
	@echo "  make setup            Create backend/.venv, install gateway + core-harness + frontend deps"
	@echo "  make setup-vla        Create isolated vla-runtime/.venv (LeRobot 0.6.1 + PyTorch CUDA)"
	@echo "  make pull-policy      Download or import & SHA-256 verify policies from policies/MANIFEST.json"
	@echo "  make download-models  Download offline CPU speech models (VAD + ASR + Kokoro v1.1)"
	@echo "  make run              Run unified single-process app on http://127.0.0.1:$(PORT)"
	@echo "  make start            Build frontend bundle and start unified app on http://127.0.0.1:$(PORT)"
	@echo "  make dev              Run backend (:$(BACKEND_PORT)) + Vite HMR (:$(FRONTEND_PORT))"
	@echo "  make test             Run core-harness, backend, vla-runtime (offline), and frontend tests"
	@echo "  make build            Typecheck and build frontend production bundle (frontend/dist)"
	@echo "  make audit-oss        Run open-source hygiene & leak check across tracked files"

setup:
	@if [ ! -x "$(BACKEND_PY)" ]; then python3 -m venv "$(BACKEND_DIR)/.venv"; fi
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python "$(BACKEND_PY)" -r "$(BACKEND_DIR)/requirements.txt"; \
		uv pip install --python "$(BACKEND_PY)" -e ./core-harness; \
	else \
		$(BACKEND_PY) -m pip install --upgrade pip; \
		$(BACKEND_PY) -m pip install -r "$(BACKEND_DIR)/requirements.txt"; \
		$(BACKEND_PY) -m pip install -e ./core-harness; \
	fi
	cd "$(FRONTEND_DIR)" && npm install

setup-vla:
	python3 scripts/setup_vla.py

pull-policy:
	python3 scripts/pull_policy.py

download-models:
	python3 scripts/download_models.py

run:
	@if [ ! -f "$(FRONTEND_DIR)/dist/index.html" ]; then \
		echo "[run] Building frontend bundle (frontend/dist) first..."; \
		cd "$(FRONTEND_DIR)" && npm run build; \
	fi
	@echo "[run] Starting unified alice-sorting-factory on http://127.0.0.1:$(PORT)"
	cd "$(BACKEND_DIR)" && .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port $(PORT) --timeout-graceful-shutdown 2

start: build run

dev:
	BACKEND_PORT=$(BACKEND_PORT) FRONTEND_PORT=$(FRONTEND_PORT) python3 scripts/dev.py

dev-backend:
	cd "$(BACKEND_DIR)" && .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port $(BACKEND_PORT) --reload --timeout-graceful-shutdown 2

dev-frontend:
	cd "$(FRONTEND_DIR)" && npx vite --host 127.0.0.1 --port $(FRONTEND_PORT) --strictPort

test:
	cd core-harness && ../$(BACKEND_DIR)/.venv/bin/pytest -q
	cd "$(BACKEND_DIR)" && .venv/bin/pytest -q
	@if [ -x "$(VLA_PY)" ]; then \
		cd "$(VLA_DIR)" && .venv/bin/pytest -q; \
	else \
		cd "$(VLA_DIR)" && ../$(BACKEND_DIR)/.venv/bin/pytest -q; \
	fi
	cd "$(FRONTEND_DIR)" && npm test

build:
	cd "$(FRONTEND_DIR)" && npm run build

audit-oss:
	python3 scripts/audit_oss_release.py
