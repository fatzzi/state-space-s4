CC     = gcc
CFLAGS = -std=c11 -Wall -O2
LIBS   = -lm

SRCS = weights.c hilbert.c uproject.c s4d.c gelu.c takelast.c fc_softmax.c forward.c benchmark.c main.c

main: $(SRCS) nn.h
	$(CC) $(CFLAGS) $(SRCS) -o main $(LIBS)

clean:
	rm -f main
