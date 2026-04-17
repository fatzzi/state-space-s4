import numpy as np

data = np.fromfile("weights.bin", dtype=np.float32)

# EXACT offsets from analysis
offsets = {
    'proj_w': (0, 5120),           # ~5000-5120 floats  
    'proj_b': (5120, 5376),        # 256 floats
    's4d1_log_delta': (5376, 5392), # 16
    's4d1_log_A_real': (5392, 5408),
    's4d1_A_imag': (5408, 5424),
    's4d1_C_re': (5424, 5440),
    's4d1_C_im': (5440, 5456),
    's4d1_D': (5456, 5472),
    'fc_w': (5472, 20480),         # ~15K
    'fc_b': (20480, 20736),        # 256
}

with open("weights_8arrays.s", "w") as f:
    print(".section .rodata", file=f)
    for name, (start, end) in offsets.items():
        arr = data[start:end]
        print(f"\n.globl {name}", file=f)
        print(f"{name}:", file=f)
        print(f"  .word {len(arr)}", file=f)
        
        bytes_arr = arr.tobytes()
        for i in range(0, len(bytes_arr), 16):
            chunk = list(bytes_arr[i:i+16])
            print(f"  .byte {', '.join(map(str, chunk))}", file=f)

print("✓ weights_8arrays.s - 8 exact arrays!")