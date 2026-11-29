.PHONY: help setup setup-vla pull-policy download-models \
	run start dev run-gui start-gui dev-gui run-debug start-debug dev-debug \
	dev-backend dev-frontend test build audit-oss

BACKEND_DIR := backend
FRONTEND_DIR := frontend
VLA_DIR := vla-runtime
BACKEND_PY := $(BACKEND_DIR)/.venv/bin/python
VLA_PY := $(VLA_DIR)/.venv/bin/python
PORT ?= 8178
BACKEND_PORT ?= 8179
FRONTEND_PORT ?= 8178
MODE ?= gui

help:
	@echo "alice-sorting-factory v1.4.0 — Cyber Sorting Factory (3D GUI & Zero-3D Debug)"
	@echo ""
	@echo "  make setup            Create backend/.venv, install gateway + core-harness + frontend deps"
	@echo "  make setup-vla        Create isolated vla-runtime/.venv (LeRobot 0.6.1 + PyTorch CUDA)"
	@echo "  make pull-policy      Download or import & SHA-256 verify policies from policies/MANIFEST.json"
	@echo "  make download-models  Download offline CPU speech models (VAD + ASR + Kokoro v1.1)"
	@echo ""
	@echo "  --- Launch Mode 1: 3D GUI (Cyber Gate + Sorting Workshop + Wasteland Alice + 3-Screen Bay) ---"
	@echo "  make run-gui          Run unified 3D GUI on http://127.0.0.1:$(PORT)"
	@echo "  make start-gui        Rebuild frontend and launch unified 3D GUI on http://127.0.0.1:$(PORT)"
	@echo "  make dev-gui          Run backend (:$(BACKEND_PORT)) + Vite HMR (:$(FRONTEND_PORT)) in 3D GUI mode"
	@echo ""
	@echo "  --- Launch Mode 2: Debug Console (Zero-3D / Zero-WebGL Pure Harness UI) ---"
	@echo "  make run-debug        Run unified zero-3D Debug Console on http://127.0.0.1:$(PORT)"
	@echo "  make start-debug      Rebuild frontend and launch zero-3D Debug Console on http://127.0.0.1:$(PORT)"
	@echo "  make dev-debug        Run backend (:$(BACKEND_PORT)) + Vite HMR (:$(FRONTEND_PORT)) in Debug mode"
	@echo ""
	@echo "  --- Default / Verification ---"
	@echo "  make run [MODE=gui|debug]    Launch unified app (default MODE=gui)"
	@echo "  make start [MODE=gui|debug]  Build frontend and launch unified app"
	@echo "  make dev [MODE=gui|debug]    Run backend + Vite HMR dev servers"
	@echo "  make test                    Run core-harness, backend, vla-runtime, and frontend tests"
	@echo "  make build                   Typecheck and build frontend production bundle (frontend/dist)"
	@echo "  make audit-oss               Run open-source hygiene & leak check across tracked files"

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

run-gui:
	python3 scripts/launch.py --mode gui --port $(PORT)

start-gui:
	python3 scripts/launch.py --mode gui --port $(PORT) --build

dev-gui:
	python3 scripts/launch.py --mode gui --dev --port $(FRONTEND_PORT) --backend-port $(BACKEND_PORT)

run-debug:
	python3 scripts/launch.py --mode debug --port $(PORT)

start-debug:
	python3 scripts/launch.py --mode debug --port $(PORT) --build

dev-debug:
	python3 scripts/launch.py --mode debug --dev --port $(FRONTEND_PORT) --backend-port $(BACKEND_PORT)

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
