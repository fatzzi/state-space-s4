#!/usr/bin/env python3
"""
extract_idx.py - Extract Hilbert idx from assembly to binary
"""
import re
import struct
import sys

# Read the assembly file
with open('data/hilbert_idx.s', 'r') as f:
    content = f.read()

# Find all .word entries (extract numbers)
pattern = r'\.word\s+([\d,\s]+)'
matches = re.findall(pattern, content)

# Flatten and convert to integers
indices = []
for match in matches:
    nums = [int(n.strip()) for n in match.split(',')]
    indices.extend(nums)

# Verify we have 4096 entries
if len(indices) != 4096:
    print(f"ERROR: Expected 4096 indices, got {len(indices)}")
    sys.exit(1)

# Write binary file (little-endian 32-bit)
with open('hilbert_idx.bin', 'wb') as f:
    for idx in indices:
        f.write(struct.pack('<I', idx))

print(f"Extracted {len(indices)} indices to hilbert_idx.bin")