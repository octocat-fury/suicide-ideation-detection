import traceback
from transformers import TFAutoModelForSequenceClassification

try:
    print("Loading BERT without from_pt=True...")
    model = TFAutoModelForSequenceClassification.from_pretrained('saved_model_BERT')
    print("Success!")
except Exception as e:
    traceback.print_exc()
