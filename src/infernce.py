import json
import joblib
import gensim
import numpy as np
from preprocessing import clean_text


model = joblib.load("/mnt/d/News Category Classification/models/lightgbm_model.pkl")
w2v_model = gensim.models.Word2Vec.load("/mnt/d/News Category Classification/models/word2vec.model")
with open("/mnt/d/News Category Classification/models/categories.json") as f:
    categories = json.load(f)


def document_vector(doc, model):
    doc = [word for word in doc if word in model.wv.key_to_index]
    return np.mean(model.wv[doc], axis=0) if doc else np.zeros(model.vector_size)


def predict_category(text):
    cleaned = clean_text(text)
    tokens = cleaned.split()
    text = text.encode("utf-8", "ignore").decode("utf-8")

    vec = document_vector(tokens, w2v_model)
    pred = model.predict([vec])[0]
    return categories.get(str(pred), "Unknown")



text = input("Enter a news text: ")
print("Category:", predict_category(text))
