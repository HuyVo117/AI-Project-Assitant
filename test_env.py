import sys
import os
print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("Current working directory:", os.getcwd())

# Test imports
try:
    import pandas as pd
    print("✅ pandas available")
except:
    print("❌ pandas not available")

try:
    import torch
    print("✅ torch available")
except:
    print("❌ torch not available")

try:
    import tiktoken
    print("✅ tiktoken available")
except:
    print("❌ tiktoken not available")