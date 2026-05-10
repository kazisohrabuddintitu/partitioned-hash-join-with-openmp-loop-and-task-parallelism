CXX      = g++
CXXFLAGS = -std=c++17 -O3 -mavx2 -fopenmp
EXTRA_CXXFLAGS =

SRCDIR = src

SEQ_SRC  = $(SRCDIR)/hashjoin_seq.cpp
LOOP_SRC = $(SRCDIR)/hashjoin_omp_loop.cpp
TASK_SRC = $(SRCDIR)/hashjoin_omp_task.cpp

SEQ_BIN  = hashjoin_seq
LOOP_BIN = hashjoin_omp_loop
TASK_BIN = hashjoin_omp_task

.PHONY: all clean

all: $(SEQ_BIN) $(LOOP_BIN) $(TASK_BIN)

$(SEQ_BIN): $(SEQ_SRC)
	$(CXX) $(CXXFLAGS) $(EXTRA_CXXFLAGS) -o $@ $<

$(LOOP_BIN): $(LOOP_SRC)
	$(CXX) $(CXXFLAGS) $(EXTRA_CXXFLAGS) -o $@ $<

$(TASK_BIN): $(TASK_SRC)
	$(CXX) $(CXXFLAGS) $(EXTRA_CXXFLAGS) -o $@ $<

clean:
	rm -f $(SEQ_BIN) $(LOOP_BIN) $(TASK_BIN)
