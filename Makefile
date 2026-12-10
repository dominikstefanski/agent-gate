.PHONY: install lint format typecheck test check demo label-sources clean

SCENARIOS := examples/bike_shop/scenarios
LABELLED := book-brake-happy book-customer-declines book-requested-time-taken fault-booking-error \
	reschedule-happy cancel-happy quote-only book-unknown-customer \
	fault-availability-timeout-once reschedule-ask-which

install:
	uv sync

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

demo:
	./scripts/demo.sh

# Regenerates the transcripts the hand labels refer to. Re-check the labels by reading
# the new transcripts if the reference agent changes.
label-sources:
	for v in v1 v2 v3; do \
		uv run agent-gate run $(addprefix $(SCENARIOS)/,$(addsuffix .yaml,$(LABELLED))) \
			--agent agent_gate_demo.agent:$$v --trials 1 --min-lower-bound 0 \
			--suite-min-lower-bound 0 --out out/labels-$$v --quiet > /dev/null; \
		cp out/labels-$$v/results.json examples/bike_shop/labels/results-$$v.json; \
	done

clean:
	rm -rf out .pytest_cache .mypy_cache .ruff_cache
