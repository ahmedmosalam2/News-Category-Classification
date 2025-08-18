import re
import os
import pandas as pd
import spacy
from spacy.tokens import token

nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    
    text = text.lower()

    text = text.encode("utf-8", "ignore").decode("utf-8")

    text = re.sub(r'http\S+|www.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)

    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    

    doc = nlp(text)
    tokens = []
    
    for token in doc:

        if (not token.is_stop and 
            not token.is_punct and 
            not token.is_space and
            len(token.text) > 2):  
            tokens.append(token.lemma_)
    
    return ' '.join(tokens)

def preprocess_and_save(input_file, output_file):

    df = pd.read_csv(input_file)
    df['cleaned_text'] = df['text'].astype(str).apply(clean_text)

    df.to_csv(output_file, index=False)
    print(f"تم حفظ البيانات المعالجة في: {output_file}")

if __name__ == "__main__":
    input_file = "data/eda_cleaned_data.csv"
    output_file = "data/processed/cleaned_reviews.csv"
    preprocess_and_save(input_file, output_file)


