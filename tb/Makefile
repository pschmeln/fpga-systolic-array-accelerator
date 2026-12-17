# =============================================================================
# tb/Makefile -- build and run every Verilator testbench
# -----------------------------------------------------------------------------
#   make test        run everything: vectors, both testbenches, mutation test
#   make mac         MAC cell testbench only
#   make array       8x8 array testbench only (needs vectors)
#   make axi         AXI wrapper testbench (E3a), 64-bit and 256-bit output
#   make vectors     regenerate test vectors from the NumPy golden model
#   make counter     the original toolchain sanity check
#   make wave-mac    open the MAC waveform in GTKWave
#   make wave-array  open the array waveform in GTKWave
#   make wave-axi    open the AXI wrapper waveform in GTKWave
#   make mutation    prove the testbenches can actually fail
#   make lint        elaborate the RTL at N=4, 8 and 16
#   make clean       remove all build output
# =============================================================================
VERILATOR ?= verilator
PYTHON    ?= python3
RTL       := ../rtl
PY        := ../python

# -Wall is not optional: Verilator's width and signedness warnings catch most
# of the bugs that would otherwise show up as mysterious wrong answers. The two
# waivers are cosmetic (file naming and an intentionally unused edge signal).
VFLAGS := --cc --trace -Wall -Wno-DECLFILENAME --build -j 4

.PHONY: all test mac array axi counter vectors mutation lint wave-mac wave-array wave-axi clean

all: test

# -----------------------------------------------------------------------------
# Test vectors come from the NumPy golden model. The array testbench is
# meaningless without them, so it depends on this target.
# -----------------------------------------------------------------------------
vectors/array_tests.txt: $(PY)/golden_model.py
	$(PYTHON) $(PY)/golden_model.py --emit --selftest --out $@

# Extra cases for the AXI wrapper: real MNIST tiles and long jobs.
vectors/axi_tests.txt: $(PY)/axi_vectors.py $(PY)/golden_model.py
	$(PYTHON) $(PY)/axi_vectors.py --out $@

vectors: vectors/array_tests.txt vectors/axi_tests.txt

# -----------------------------------------------------------------------------
# 1. The MAC cell (Phase 1, Track A, step 1)
# -----------------------------------------------------------------------------
obj_mac/Vmac_cell: $(RTL)/mac_cell.v tb_mac_cell.cpp
	$(VERILATOR) $(VFLAGS) $(RTL)/mac_cell.v --exe tb_mac_cell.cpp \
		--top-module mac_cell --Mdir obj_mac --prefix Vmac_cell -o Vmac_cell

mac: obj_mac/Vmac_cell
	./obj_mac/Vmac_cell

# -----------------------------------------------------------------------------
# 2. The 8x8 array (Phase 1, Track A, step 2) -- the Phase 1 definition of done
# -----------------------------------------------------------------------------
obj_array/Vsystolic_array: $(RTL)/systolic_array.v $(RTL)/mac_cell.v \
                           tb_systolic_array.cpp
	$(VERILATOR) $(VFLAGS) $(RTL)/systolic_array.v $(RTL)/mac_cell.v \
		--exe tb_systolic_array.cpp --top-module systolic_array \
		--Mdir obj_array --prefix Vsystolic_array -o Vsystolic_array

array: obj_array/Vsystolic_array vectors/array_tests.txt
	./obj_array/Vsystolic_array vectors/array_tests.txt

# -----------------------------------------------------------------------------
# 3. The AXI wrapper (E3a). Built twice: OUT_W=64 is the board configuration
#    (4 output beats per result row); OUT_W=256 sends a whole row per beat, so
#    its job time must equal the Phase 1 figure M + 3N - 1. --x-initial unique
#    lets the testbench start every un-reset register from a random value.
# -----------------------------------------------------------------------------
AXI_SRC := $(RTL)/systolic_axi.v $(RTL)/systolic_array.v $(RTL)/mac_cell.v
AXI_VFLAGS = $(VFLAGS) --x-assign unique --x-initial unique

obj_axi%/Vsystolic_axi: $(AXI_SRC) tb_systolic_axi.cpp
	$(VERILATOR) $(AXI_VFLAGS) -GOUT_W=$* -CFLAGS -DOUT_W=$* $(AXI_SRC) \
		--exe tb_systolic_axi.cpp --top-module systolic_axi \
		--Mdir obj_axi$* --prefix Vsystolic_axi -o Vsystolic_axi

axi: obj_axi64/Vsystolic_axi obj_axi256/Vsystolic_axi vectors
	./obj_axi64/Vsystolic_axi
	./obj_axi256/Vsystolic_axi

# -----------------------------------------------------------------------------
# 4. The original toolchain sanity check (Phase 0)
# -----------------------------------------------------------------------------
obj_counter/Vcounter: $(RTL)/counter.v tb_counter.cpp
	$(VERILATOR) $(VFLAGS) $(RTL)/counter.v --exe tb_counter.cpp \
		--top-module counter --Mdir obj_counter --prefix Vcounter -o Vcounter

counter: obj_counter/Vcounter
	./obj_counter/Vcounter

# -----------------------------------------------------------------------------
mutation:
	$(PYTHON) ../scripts/mutation_test.py

# Nothing in the C++ testbenches elaborates the RTL at any N other than 8, so a
# generate-loop bug that only shows up at another size would go unnoticed. This
# gate is cheap insurance.
lint:
	@for n in 4 8 16; do \
		echo "  lint N=$$n"; \
		$(VERILATOR) --lint-only -Wall -Wno-DECLFILENAME --top-module systolic_array \
			-GN=$$n $(RTL)/systolic_array.v $(RTL)/mac_cell.v || exit 1; \
		$(VERILATOR) --lint-only -Wall -Wno-DECLFILENAME --top-module systolic_axi \
			-GN=$$n $(AXI_SRC) || exit 1; \
	done
	@echo "  RTL elaborates clean at N=4, 8, 16 (array and AXI wrapper)"

test: lint mac array axi mutation
	@echo ""
	@echo "==============================================="
	@echo " Phase 1 Track A: all RTL tests passed"
	@echo "==============================================="

wave-mac: mac
	gtkwave waves_mac_cell.vcd &

wave-array: array
	gtkwave waves_systolic_array.vcd &

wave-axi: axi
	gtkwave waves_systolic_axi_w64.vcd waves_systolic_axi.gtkw &

clean:
	rm -rf obj_dir obj_mac obj_array obj_axi64 obj_axi256 obj_counter *.vcd axi_cycles_*.csv
