#!/usr/bin/env python3
import numpy as np
import sys
import argparse

def bin_to_asm_array(infile, symbol_name, out_file=sys.stdout):
    """Convert binary float32 file to .globl .byte array"""
    data = np.fromfile(infile, dtype=np.float32)
    print(f".globl {symbol_name}", file=out_file)
    print(f"{symbol_name}:", file=out_file)
    print(f"  .word {len(data)}  # {len(data)*4} bytes", file=out_file)
    for i in range(0, len(data), 4):  # 4 bytes per float32
        chunk = data[i:i+4]
        bytes_chunk = chunk.view(np.uint8).tolist()
        bytes_str = ", ".join(f"{b}" for b in bytes_chunk)
        print(f"  .byte {bytes_str}", file=out_file)
    print("", file=out_file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_files", nargs="+", help="input .bin files")
    parser.add_argument("-o", "--output", default="weights.s", help="output asm file")
    args = parser.parse_args()
    
    with open(args.output, "w") as f:
        print(".section .rodata", file=f)
        print("# Generated weights - DO NOT EDIT", file=f)
        print("", file=f)
        
        for infile in args.input_files:
            symbol = infile.rsplit(".", 1)[0].replace("-", "_")
            print(f"Converting {infile} -> {symbol}", file=sys.stderr)
            bin_to_asm_array(infile, symbol, f)