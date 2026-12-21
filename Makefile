CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic

atg: atg.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

probe: probe.cpp atg.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

distance: distance.cpp atg.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

sparse: sparse.cpp atg.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

latent: latent.cpp atg.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

.PHONY: test bench clean
test: atg probe distance sparse latent
	python3 test.py

bench: atg
	python3 bench.py

clean:
	$(RM) atg probe distance sparse latent
