RTL_PY ?= $(shell python3 verification/toolchain.py)
SIM ?= verilator

.PHONY: test-python lint test-rtl-unit test-dense test-random test-integration rtl-eval demo waveform notebook results vivado

test-python:
	python -m pytest verification/test_python.py -q

lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-MULTITOP rtl/edge_accelerator.sv
	verilator --lint-only -Wall -Wno-DECLFILENAME rtl/edge_accelerator.sv rtl/edge_accelerator_top.sv --top-module edge_accelerator_top

test-rtl-unit:
	PYTHONPATH=. EDGEACCEL_SIM=$(SIM) $(RTL_PY) -m pytest verification/test_rtl.py -k "not dense_random and not mnist_sample_zero" -q

test-dense:
	PYTHONPATH=. EDGEACCEL_SIM=$(SIM) $(RTL_PY) -m pytest verification/test_rtl.py -k dense_accelerator -q

test-random:
	PYTHONPATH=. EDGEACCEL_SIM=$(SIM) EDGEACCEL_RANDOM_CASES=1000 $(RTL_PY) -m pytest verification/test_rtl.py -k dense_random -q

test-integration:
	PYTHONPATH=. EDGEACCEL_SIM=$(SIM) $(RTL_PY) -m pytest verification/test_rtl.py -k "small_two_layer_top or mnist_sample_zero" -q

rtl-eval:
	PYTHONPATH=. EDGEACCEL_SIM=$(SIM) $(RTL_PY) src/run.py rtl-eval --sample 0 --samples 25 --macs 8 --simulator $(SIM) --rerun

demo:
	python src/run.py demo --sample 0 --macs 8

waveform:
	gtkwave results/waveforms/full_network_sample0_mac8.vcd

notebook:
	python notebook/build_notebook.py

results:
	python src/run.py compare

vivado:
	@command -v vivado >/dev/null || { echo 'Vivado is unavailable on PATH; use the Windows dashboard or the discovered vivado.bat.'; exit 1; }
	@for lanes in 1 4 8; do vivado -mode batch -source vivado/build.tcl -tclargs $$lanes || echo "MAC $$lanes did not complete; see its Vivado log"; done
	python -c "from dashboard.result_loader import refresh_vivado_summary; refresh_vivado_summary()"
