# EdgeAccel-AI

**Design and RTL Verification of a Quantized Neural-Network Edge Accelerator for FPGA-Based SoCs**

Edge AI means running inference near a sensor or device. EdgeAccel-AI studies the path from a trained neural network to a clocked, verified FPGA accelerator. MNIST is a controlled 28×28 grayscale benchmark; digit recognition is the workload, while quantization, numerical equivalence, MAC parallelism and FPGA feasibility are the research subjects. This is not a production edge-AI product or a measured FPGA-board deployment.

## Aim and research questions

The aim is to design, implement and verify a parameterised INT8 neural-network inference accelerator at RTL level for FPGA-based edge computing, then evaluate classification accuracy, numerical correctness, latency, parallelism, FPGA resources and timing.

1. How does INT8 quantization affect FP32 classification accuracy?
2. Can SystemVerilog RTL reproduce the Python integer reference bit-exactly?
3. How do 1, 4 and 8 MAC lanes change simulated inference cycles?
4. How do they change resource use, timing and feasibility on XC7Z020?
5. What trade-off emerges across accuracy, correctness, cycles and FPGA feasibility?

The experiment follows: **train FP32 → quantize to INT8 → define the integer oracle → build RTL → verify with cocotb/Verilator → compare MAC counts → implement the core in Vivado → analyse trade-offs**.

## How the system works

An official MNIST image is flattened from 28×28 pixels to 784 inputs. The PyTorch FP32 network is `Dense(784→64) → ReLU → Dense(64→10) → argmax`. A neural network is useful here because its dense layers exercise thousands of multiply-accumulate operations while retaining a clear reference answer. FP32 is the trained floating-point baseline. Quantization scales, rounds and clips values into signed 8-bit integers so the hardware can use narrower arithmetic. Biases and accumulation use INT32; exact multiplier, shift, rounding and saturation rules are documented in [`docs/ARITHMETIC_SPEC.md`](docs/ARITHMETIC_SPEC.md).

There are **two different ground truths**:

| Question | Ground truth | What is compared |
|---|---|---|
| Was the digit classified correctly? | Official MNIST label | FP32/INT8 predicted class versus label |
| Did hardware compute correctly? | `src/integer_reference.py` | All 64 hidden outputs and all ten logits versus RTL |

The Python integer reference defines exact arithmetic. RTL (register-transfer level) describes clocked registers, buffers, control and arithmetic in SystemVerilog. A MAC is `accumulator ← accumulator + input × weight`; 1, 4 or 8 lanes process different amounts of work in parallel. cocotb drives reset, clocks, inputs and outputs as a Python testbench. Verilator is the primary SystemVerilog simulator; Icarus is a secondary sanity check. An independent Vivado XSIM behavioral testbench checks the same exported model and MNIST sample 0 at 8 MACs. A VCD waveform records the Verilator signal transitions for GTKWave; XSIM saves a native `.wdb` waveform database. Neither is a physical FPGA capture or a post-route timing measurement.

An FPGA is a configurable logic device. The target is the Zynq-7000 SoC part `xc7z020clg400-1` with a **100 MHz target** (10 ns period). Vivado synthesizes RTL into device resources and attempts placement/routing. LUTs implement logic and distributed RAM; FFs are flip-flop registers; DSPs are arithmetic blocks; BRAM tiles are dedicated block memory. WNS is worst negative setup slack and TNS is total negative setup slack. Negative WNS means the 100 MHz constraint was not met. These are design-tool estimates and feasibility results, distinct from simulator cycles or board measurements.

## Measured evidence

| Experiment | Observed result |
|---|---:|
| FP32, official 10,000 test images | 9,686 correct; 96.86% |
| INT8, same 10,000 images | 9,689 correct; 96.89% |
| Python arithmetic suite | 29/29 passed |
| RTL pytest suite | 23/23 passed in the verified baseline |
| Random RTL workloads | 1,000 per MAC count; 3,000 total passed |
| Full-network RTL subset | 25/25 images: exact hidden and ten-logit vectors; zero mismatches |
| Sample 0 | MNIST label, FP32, INT8 and RTL all predict 7; 64/64 hidden and 10/10 logits exact |
| Independent Vivado XSIM behavioral check, sample 0 at 8 MACs | 64/64 hidden and 10/10 logits exact; prediction 7; 6,502 cycles; native waveform saved |

The +0.03 percentage-point INT8 difference occurred in this trained run. It does not show that INT8 is generally more accurate. The 10,000-image accuracy evaluation is software; the 25-image subset is RTL verification.

XSIM evidence is in `results/vivado/xsim_sample0_mac8/summary.json`, `xsim_output.log`, `xsim_waveform.wdb`, `xsim_waveform.wcfg`, `xsim_waveform.vcd` and the plotted `xsim_waveform.png`. `vivado/run_xsim.py` prepares actual exported INT8 tensors, compiles the RTL with `xvlog`/`xelab`, and runs the self-checking `vivado/xsim_mnist_tb.sv` with XSIM. This cross-simulator result verifies behavior; it does **not** override the separate Vivado implementation result that 100 MHz timing failed.

| MAC lanes | Simulated inference cycles | Speed-up versus 1 MAC |
|---:|---:|---:|
| 1 | 50,966 | 1.000× |
| 4 | 12,854 | 3.965× |
| 8 | 6,502 | 7.839× |

Cycles cover the accelerator inference transaction after model/input loading. They do not include host transfer, PC-to-FPGA latency or board execution.

### Actual Vivado 2026.1 experiment

The core exposes more logical top-level ports than the package has usable physical I/O pins, so the implemented experiment is an **out-of-context accelerator-core** flow without a board pinout. The table uses the **same synthesis stage** for comparable LUT/FF/DSP/BRAM counts. WNS/TNS are valid only after routing. Raw reports and logs are in `results/vivado/mac1`, `mac4` and `mac8`; `results/vivado/fpga_results.json` records parsed provenance and unavailable values as `null`.

| MAC | Synthesis LUT / 53,200 | LUT as memory / 17,400 | FF | DSP | BRAM tiles | Placement / route | Post-route WNS / TNS |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 14,212 | 9,764 | 132 | 9 | 0 | Routed; timing failed | −33.215 ns / −941.211 ns |
| 4 | 58,814 | 38,852 | 153 | 12 | 0 | Placement DRC resource failure; no route | unavailable |
| 8 | 123,481 | 77,636 | 182 | 16 | 0 | Placement DRC resource failure; no route | unavailable |

The **1-MAC post-route LUT count is 14,225**; its table value is 14,212 because the cross-configuration resource comparison uses synthesis consistently. The FF count 132 comes directly from Vivado's `Slice Registers` row, not an inferred estimate. Vivado reported `DRC UTLZ-1` for the 4-MAC and independent 8-MAC attempts: both require more LUT memory than the device provides, and their total LUT counts also exceed capacity. There is no valid routed timing for those configurations. The 1-MAC routed core fails its internal 100 MHz timing target. Out-of-context timing does not characterize external I/O or a board clock source, so this is not board timing signoff.

The measured trade-off is clear: more MAC lanes cut simulated cycles, but 4 and 8 lanes do not fit this FPGA as implemented. Even the routable 1-MAC core does not meet the requested timing. No power consumption, achieved board throughput or physical-board runtime is claimed.

## Install and launch on Windows

From the project root in PowerShell:

```powershell
.\scripts\setup_windows.ps1
.\scripts\run_dashboard.ps1
```

If PowerShell script execution is restricted, use `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1` and the equivalent dashboard command. Setup creates `.venv`, installs `requirements.txt`, checks Python imports and reports optional tools. It does not retrain or run RTL/Vivado. The dashboard opens at `http://127.0.0.1:8501` and offers Overview, Run Experiment, Accuracy, RTL Verification, Performance, FPGA, Waveform and Logs. The suggested live demo is one fresh sample-0 Verilator run with existing measured Vivado evidence. Heavy FPGA runs start only when selected explicitly.

Optional local tools: WSL with Verilator, a Python environment containing cocotb/pytest/NumPy, Icarus and GTKWave; Vivado for FPGA analysis. The dashboard discovers a suitable WSL Python and Vivado installation at runtime. If needed, set `EDGEACCEL_RTL_PYTHON` to the interpreter's **WSL path** and `EDGEACCEL_VIVADO` to the Vivado executable or installation directory. Evidence paths are stored relative to this repository so the project can be moved.

## CLI and source files

```powershell
py -3 -m pytest verification/test_python.py -q
py -3 src/run.py evaluate
py -3 src/run.py demo --sample 0 --macs 8
py -3 src/run.py compare
py -3 notebook/build_notebook.py
```

`src/run.py` is the CLI. `src/model_pipeline.py` owns training, saved model loading, quantization and software evaluation. `src/integer_reference.py` is the exact numerical oracle. `rtl/edge_accelerator.sv` and `rtl/edge_accelerator_top.sv` are the real hardware. `verification/` holds cocotb, Python and RTL tests. `dashboard/` orchestrates those sources and parses evidence; it does not duplicate the science. `notebook/EdgeAccel_AI_Complete_Experiment.ipynb` is the executed research notebook. Its Run All uses saved RTL/Vivado evidence and does not retrain or launch long physical-design runs.

For a **fresh** Verilator sample run in WSL, from this project root:

```bash
RTL_PY=$(python3 verification/toolchain.py)
PYTHONPATH=. "$RTL_PY" src/run.py rtl --sample 0 --macs 8 --simulator verilator --rerun
PYTHONPATH=. EDGEACCEL_SIM=verilator EDGEACCEL_RANDOM_CASES=1000 "$RTL_PY" -m pytest verification/test_rtl.py -q
verilator --lint-only -Wall -Wno-DECLFILENAME rtl/edge_accelerator.sv rtl/edge_accelerator_top.sv --top-module edge_accelerator_top
gtkwave results/waveforms/full_network_sample0_mac8.vcd
```

Without `--rerun`, the CLI may return an exact-checked saved result and labels it cached. Icarus can be selected with `--simulator icarus`; the evidence provenance remains simulator-specific.

For Vivado, select the FPGA page's explicit buttons or invoke the discovered `vivado.bat` from the project root:

```powershell
$vivado = py -3 -c "from dashboard.backend import find_vivado; print(find_vivado())"
& $vivado -mode batch -source vivado/build.tcl -tclargs 1
& $vivado -mode batch -source vivado/build.tcl -tclargs 4
& $vivado -mode batch -source vivado/build.tcl -tclargs 8
py -3 -c "from dashboard.result_loader import refresh_vivado_summary; refresh_vivado_summary()"
```

A nonzero Vivado exit for a resource-limited configuration is part of the measured result; inspect its raw log and parsed `summary.json`. The FPGA page offers native Vivado checkpoint inspection when a synthesized or routed checkpoint exists.

## Limits

MNIST is a simple benchmark. The exported model uses INT8 dense layers and fixed dimensions. Exact RTL evidence covers the executed tests and 25 full-network MNIST samples, not every possible image or parameter. Out-of-context FPGA implementation is not a complete board design; external I/O timing, clock source, bitstream loading, physical power and host-to-board latency were not measured. The 100 MHz target was not met by the routed 1-MAC result, and neither 4 nor 8 MAC reached route on XC7Z020. Throughput at a deployed FPGA clock is therefore not claimed.
