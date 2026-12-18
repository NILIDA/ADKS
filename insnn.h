CC ?= gcc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra
# Windows (MinGW): mingw32-make; вместо -lm ничего не нужно
all: insnn_cli
insnn_cli: insnn.c insnn_cli.c insnn.h weights.h
	$(CC) $(CFLAGS) -D_POSIX_C_SOURCE=199309L insnn.c insnn_cli.c -o insnn_cli -lm
weights.h:
	python export_weights.py ../runs/D_reg_s2.pt
clean:
	rm -f insnn_cli insnn_cli.exe *.o
test: insnn_cli
	python verify.py
