# Makefile for compiling clifford-linear and main

CC = g++
CFLAGS = -Wall -g -fsanitize=address
SOURCEDIR = source
SRCS = $(SOURCEDIR)/clifford-linear.c $(SOURCEDIR)/tsc.h 

TARGETDIR = build
TARGET = $(TARGETDIR)/program.out

.PHONY: all clean perf
all: $(TARGET)

perf:
	$(CC) $(CFLAGS) -o $(TARGETDIR)/perf $(SOURCEDIR)/perf.cpp $(SRCS)

$(TARGET): $(SRCS)
	@$(CC) $(CFLAGS) -o $(TARGET) $(SOURCEDIR)/test.cpp $(SRCS)
	@echo "Compilation complete. Running './$(TARGET)' to execute the program."
	./$(TARGET)
	rm -f $(TARGET)

clean:
	rm -f $(TARGET) $(TARGETDIR)/perf
