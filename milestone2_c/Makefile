# Compiler and flags
CC = gcc
CFLAGS = -std=c11 -O2 -Wall
LDFLAGS = -lm

# Default target
all: main test
	@echo "Build completed for both main and test."

# Build main executable
main: main.c nn.c  nn.h
	$(CC) $(CFLAGS) main.c nn.c -o main $(LDFLAGS)
	@echo "Executable 'main' created."

# Build test executable
test: test.c nn.c nn.h
	$(CC) $(CFLAGS) test.c nn.c  -o test $(LDFLAGS)
	@echo "Executable 'test' created."

# Clean
clean:
	rm -f main test
	@echo "Cleaned up generated files."