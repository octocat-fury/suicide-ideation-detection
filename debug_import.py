import sys
print(f"Python version: {sys.version}")
try:
    import transformers
    print(f"Transformers version: {transformers.__version__}")
    from transformers import AutoTokenizer
    print("Successfully imported AutoTokenizer")
except ImportError as e:
    print(f"ImportError: {e}")
    import traceback
    traceback.print_exc()
except Exception as e:
    print(f"An error occurred: {e}")
    import traceback
    traceback.print_exc()
