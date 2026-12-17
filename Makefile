.PHONY: install run test lint doctor sleep clean

install:
	./scripts/install.sh

run:
	.venv/bin/mastisk

test:
	MASTISK_EMBED_PROVIDER=hash .venv/bin/pytest

lint:
	.venv/bin/ruff check src tests

doctor:
	.venv/bin/mastisk doctor

sleep:
	.venv/bin/mastisk sleep

clean:
	rm -rf .venv build dist *.egg-info .pytest_cache .ruff_cache
