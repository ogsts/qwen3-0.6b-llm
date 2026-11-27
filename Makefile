CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  := -lm

qwen3_engine: engine.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f qwen3_engine

.PHONY: clean
