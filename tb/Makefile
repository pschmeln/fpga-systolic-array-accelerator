# Builds and runs the Verilator sanity-check testbench for rtl/counter.v
VERILATOR = verilator
TOP = counter
RTL_DIR = ../rtl

.PHONY: all sim wave clean

all: sim

obj_dir/V$(TOP): $(RTL_DIR)/$(TOP).v tb_$(TOP).cpp
	$(VERILATOR) --cc $(RTL_DIR)/$(TOP).v --exe tb_$(TOP).cpp \
		--trace -Wall -Wno-DECLFILENAME --build

sim: obj_dir/V$(TOP)
	./obj_dir/V$(TOP)

wave: sim
	gtkwave waves.vcd &

clean:
	rm -rf obj_dir waves.vcd
