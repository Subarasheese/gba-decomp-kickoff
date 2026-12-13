PYTHON ?= $(shell [ -x toolchain/venv/bin/python ] && echo toolchain/venv/bin/python || echo python3)
TOOLS  ?= tools
ROM    ?= baserom.gba
TOOLCHAIN ?= toolchain
LIFT_MAX ?= 16384
LIFT_ARGS ?=

.PHONY: all setup rom units rom-units rom-c check progress lift lift-batch lift-match census clean
all: rom-c

setup:
	@mkdir -p build
	$(PYTHON) $(TOOLS)/identify_compiler.py $(TOOLCHAIN) $(ROM) --json build/identify.json
	$(PYTHON) $(TOOLS)/split_rom.py $(ROM) --hits build/identify.json --json config/discovered.json --tsv build/functions.tsv
	$(PYTHON) $(TOOLS)/map_libraries.py $(TOOLCHAIN) $(ROM) --json config/library.json
	$(PYTHON) $(TOOLS)/split_units.py .

units:
	$(PYTHON) $(TOOLS)/split_units.py .

rom:
	$(PYTHON) $(TOOLS)/build_baseline.py .

rom-units: units
	$(PYTHON) $(TOOLS)/build_units.py .

rom-c: units
	$(PYTHON) $(TOOLS)/build_units.py . --check-c

check:
	$(PYTHON) $(TOOLS)/match_function.py . --all

progress:
	$(PYTHON) $(TOOLS)/progress.py .

lift:
	$(PYTHON) $(TOOLS)/lift_all.py . $(LIFT_ARGS)

lift-batch:
	$(PYTHON) $(TOOLS)/batch_equiv.py . --max-size $(LIFT_MAX) $(LIFT_ARGS)

lift-match:
	$(PYTHON) $(TOOLS)/batch_lift.py . $(LIFT_ARGS)

census:
	$(PYTHON) $(TOOLS)/census.py .

clean:
	rm -rf build
