.PHONY: run test static leak verify demo fsdd-dryrun train-smoke export model-card docker-build docker-run

PYTHON ?= python3
STUDIO_DIR := halfsecond-studio

run:
	./$(STUDIO_DIR)/start.sh

test:
	cd $(STUDIO_DIR) && $(PYTHON) -m pytest tests/test_backend.py -W error -v

static:
	cd $(STUDIO_DIR) && $(PYTHON) tests/verify_static.py

leak:
	cd $(STUDIO_DIR) && $(PYTHON) scripts/verify_no_leak.py

verify: static leak test
	@echo "All static, adversarial leak-guard, and backend checks PASSED."

fsdd-dryrun:
	cd $(STUDIO_DIR) && $(PYTHON) scripts/run_fsdd_benchmark.py --dry-run

train-smoke:
	cd $(STUDIO_DIR) && $(PYTHON) scripts/train_selector.py --epochs 8

export:
	cd $(STUDIO_DIR) && $(PYTHON) scripts/export_repro_bundle.py

model-card:
	cd $(STUDIO_DIR) && $(PYTHON) -m backend.experiment_cli export-model-card --out ../MODEL_CARD.md

demo: verify export
	@echo "HalfSecond Studio verified and export bundle generated in $(STUDIO_DIR)/results/."

docker-build:
	docker build -t halfsecond-studio:latest .

docker-run:
	docker run --rm -p 8000:8000 halfsecond-studio:latest
