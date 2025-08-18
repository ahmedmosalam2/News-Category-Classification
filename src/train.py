from gensim.models import Word2Vec
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

if __name__ == "__main__":
    input_file = "/mnt/d/News Category Classification/data/processed/cleaned_reviews.csv"

    df = pd.read_csv(input_file)

    output_file = "/mnt/d/News Category Classification/data/processed/cleaned_reviews_v2.csv"
    df.to_csv(output_file, index=False)
    df['tokens'] = df['cleaned_text'].apply(lambda x: x.split())
    sentences = df['tokens'].tolist()

    if not os.path.exists("models"):
        os.makedirs("models")
    wr2vec = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)
    wr2vec.save("models/word2vec.model")


    def document_vector(doc, model):
        doc = [word for word in doc if word in model.wv.key_to_index]
        return np.mean(model.wv[doc], axis=0) if doc else np.zeros(model.vector_size)
    X = np.array([document_vector(doc, wr2vec) for doc in df['tokens']])
    X_input = pd.DataFrame(X)

   

    y = df['Class Index']

    X_train, X_test, y_train, y_test = train_test_split(X_input, y, test_size=0.2, random_state=42)

    model = lgb.LGBMClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    print("Accuracy:", accuracy_score(y_test, y_pred))

    joblib.dump(model, 'models/lightgbm_model.pkl')
