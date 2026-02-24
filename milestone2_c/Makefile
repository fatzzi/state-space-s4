# Compiler and flags
CC = gcc
CFLAGS = -std=c11 -O2 -Wall
LDFLAGS = -lm

# Default target: build both executables
all: main test
	@echo "Build completed for both main and test."

# Build main executable from main.c and nn.c
main: main.c nn.c nn.h
	$(CC) $(CFLAGS) main.c nn.c -o main $(LDFLAGS)
	@echo "Executable 'main' created."

# Build test executable from test.c and nn.c
test: test.c nn.c nn.h
	$(CC) $(CFLAGS) test.c nn.c -o test $(LDFLAGS)
	@echo "Executable 'test' created."

# Clean generated files
clean:
	rm -f main test
	@echo "Cleaned up generated files."