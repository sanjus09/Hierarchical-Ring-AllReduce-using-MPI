CXX      = mpicxx
CXXFLAGS = -O3 -std=c++11 -Wall -Iinclude

TARGETS  = bin/bench_calibration bin/bench_allreduce bin/bench_adaptive

all: $(TARGETS)

bin:
	mkdir -p bin

bin/bench_calibration: src/bench_calibration.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@
	chmod o+rx $@

bin/bench_allreduce: src/bench_allreduce.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@
	chmod o+rx $@

bin/bench_adaptive: src/bench_adaptive.cpp include/topo_selector.hpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@
	chmod o+rx $@

plots:
	python3 scripts/plot_replication.py
	python3 scripts/plot_extension.py

clean:
	rm -rf bin

.PHONY: all plots clean

bin/bench_hybrid: src/bench_hybrid.cpp | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@
	chmod o+rx $@

bin/bench_adaptive_hybrid: src/bench_adaptive_hybrid.cpp | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@
	chmod o+rx $@
