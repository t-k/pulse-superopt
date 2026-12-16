PYTHON ?= python3
CLANG ?= /opt/homebrew/opt/llvm@22/bin/clang
PULSE_EQUIV_ROOT ?= /Users/tk/work/pulse-equiv
CPU ?= apple-m5

.PHONY: doctor spike-prove spike-bench spike clean

doctor:
	$(PYTHON) scripts/doctor.py

spike-prove: doctor
	$(PYTHON) scripts/spike_prove.py --clang $(CLANG) --cpu $(CPU) --pulse-equiv $(PULSE_EQUIV_ROOT)

spike-bench: doctor
	$(PYTHON) scripts/spike_bench.py --clang $(CLANG) --cpu $(CPU)

spike: spike-prove spike-bench

clean:
	rm -rf build/
