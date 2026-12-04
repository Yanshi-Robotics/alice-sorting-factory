.PHONY: help setup setup-vla pull-policy download-models \
	run start dev run-3d-factory start-3d-factory dev-3d-factory run-naive start-naive dev-naive \
	dev-backend dev-frontend test build audit-oss

BACKEND_DIR := backend
FRONTEND_DIR := frontend
VLA_DIR := vla-runtime
BACKEND_PY := $(BACKEND_DIR)/.venv/bin/python
VLA_PY := $(VLA_DIR)/.venv/bin/python
PORT ?= 8178
BACKEND_PORT ?= 8179
FRONTEND_PORT ?= 8178
MODE ?= 3d-factory

help:
	@echo "alice-sorting-factory v2.0.0 — Cyber Sorting Factory (3D Factory Mode & Naive Mode)"
	@echo ""
	@echo "  make setup              Create backend/.venv, install gateway + core-harness + frontend deps"
	@echo "  make setup-vla          Create isolated vla-runtime/.venv (LeRobot 0.6.1 + PyTorch CUDA)"
	@echo "  make pull-policy        Download or import & SHA-256 verify policies from policies/MANIFEST.json"
	@echo "  make download-models    Download offline CPU speech models (VAD + ASR + Kokoro v1.1)"
	@echo ""
	@echo "  --- Launch Mode 1: 3D Factory Mode (default: Cyber Gate + Sorting Workshop + Alice VRM) ---"
	@echo "  make run-3d-factory     Run unified 3D Factory Mode on http://127.0.0.1:$(PORT)"
	@echo "  make start-3d-factory   Rebuild frontend and launch unified 3D Factory Mode on http://127.0.0.1:$(PORT)"
	@echo "  make dev-3d-factory     Run backend (:$(BACKEND_PORT)) + Vite HMR (:$(FRONTEND_PORT)) in 3D Factory Mode"
	@echo ""
	@echo "  --- Launch Mode 2: Naive Mode (Zero-3D / Zero-WebGL Pure Harness Console) ---"
	@echo "  make run-naive          Run unified zero-3D Naive Mode on http://127.0.0.1:$(PORT)"
	@echo "  make start-naive        Rebuild frontend and launch unified zero-3D Naive Mode on http://127.0.0.1:$(PORT)"
	@echo "  make dev-naive          Run backend (:$(BACKEND_PORT)) + Vite HMR (:$(FRONTEND_PORT)) in Naive Mode"
	@echo ""
	@echo "  --- Default / Verification ---"
	@echo "  make run [MODE=3d-factory|naive]    Launch unified app (default MODE=3d-factory)"
	@echo "  make start [MODE=3d-factory|naive]  Build frontend and launch unified app"
	@echo "  make dev [MODE=3d-factory|naive]    Run backend + Vite HMR dev servers"
	@echo "  make test                           Run core-harness, backend, vla-runtime, and frontend tests"
	@echo "  make build                          Typecheck and build frontend production bundle (frontend/dist)"
	@echo "  make audit-oss                      Run open-source hygiene & leak check across tracked files"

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
	python3 scripts/launch.py --mode $(MODE) --port $(PORT)

start:
	python3 scripts/launch.py --mode $(MODE) --port $(PORT) --build

dev:
	python3 scripts/launch.py --mode $(MODE) --dev --port $(FRONTEND_PORT) --backend-port $(BACKEND_PORT)

run-3d-factory:
	python3 scripts/launch.py --mode 3d-factory --port $(PORT)

start-3d-factory:
	python3 scripts/launch.py --mode 3d-factory --port $(PORT) --build

dev-3d-factory:
	python3 scripts/launch.py --mode 3d-factory --dev --port $(FRONTEND_PORT) --backend-port $(BACKEND_PORT)

run-naive:
	python3 scripts/launch.py --mode naive --port $(PORT)

start-naive:
	python3 scripts/launch.py --mode naive --port $(PORT) --build

dev-naive:
	python3 scripts/launch.py --mode naive --dev --port $(FRONTEND_PORT) --backend-port $(BACKEND_PORT)

dev-backend:
	ALICE_UI_MODE=$(MODE) sh -c 'cd "$(BACKEND_DIR)" && .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port $(BACKEND_PORT) --reload --timeout-graceful-shutdown 2'

dev-frontend:
	VITE_DEFAULT_UI_MODE=$(MODE) sh -c 'cd "$(FRONTEND_DIR)" && npx vite --host 127.0.0.1 --port $(FRONTEND_PORT) --strictPort'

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
