import traceback
from transformers import TFAutoModelForSequenceClassification

try:
    print("Loading BERT...")
    model = TFAutoModelForSequenceClassification.from_pretrained('saved_model_BERT', from_pt=True)
    print("Success!")
except Exception as e:
    traceback.print_exc()
