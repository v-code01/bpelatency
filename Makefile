CXX      ?= clang++
CXXFLAGS ?= -std=c++20 -O3 -march=native -Wall -Wextra -Werror -Isrc
BIN := bin
SRC := src
.PHONY: all test clean
all: $(BIN)/encode_cli $(BIN)/bench
$(BIN)/encode_cli: $(SRC)/encode_cli.cpp $(SRC)/bpe.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) $(SRC)/encode_cli.cpp -o $@
$(BIN)/bench: $(SRC)/bench.cpp $(SRC)/bpe.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) $(SRC)/bench.cpp -o $@
$(BIN)/test_bpe: tests/test_bpe.cpp $(SRC)/bpe.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) tests/test_bpe.cpp -o $@
test: $(BIN)/test_bpe
	$(BIN)/test_bpe
$(BIN):
	mkdir -p $(BIN)
clean:
	rm -rf $(BIN)
