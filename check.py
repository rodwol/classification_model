# check_model.py
import os

model_path = "models/run_20251126T200721Z/ckpt.h5"

print(f"File exists: {os.path.exists(model_path)}")
print(f"File size: {os.path.getsize(model_path)} bytes")

try:
    with open(model_path, 'rb') as f:
        header = f.read(8)
        print(f"First 8 bytes (hex): {header.hex()}")
        print(f"First 8 bytes (repr): {repr(header)}")
        
        # HDF5 signature: \x89HDF\r\n\x1a\n
        hdf5_sig = b'\x89HDF\r\n\x1a\n'
        print(f"Is HDF5 signature: {header == hdf5_sig}")
        
        if header != hdf5_sig:
            print("\nFile appears to be corrupted or not an HDF5 file.")
            print("Expected hex: 894844460d0a1a0a")
            print(f"Got hex:      {header.hex()}")
            
except Exception as e:
    print(f"Error reading file: {e}")