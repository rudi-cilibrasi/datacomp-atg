CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic

atg: atg.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

.PHONY: test bench clean
test: atg
	python3 test.py

bench: atg
	python3 bench.py

clean:
	$(RM) atg
