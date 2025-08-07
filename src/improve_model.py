import pandas as pd
import numpy as np
from gensim.models import Word2Vec
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import json
from preprocessing import clean_text

def document_vector(doc, model):
    doc = [word for word in doc if word in model.wv.key_to_index]
    return np.mean(model.wv[doc], axis=0) if doc else np.zeros(model.vector_size)

def improve_model():
    print("🚀 Starting model improvement...")
    
    # تحميل البيانات
    print("📊 Loading data...")
    df = pd.read_csv("data/eda_cleaned_data.csv")
    
    # تحليل البيانات
    print(f"📈 Total samples: {len(df)}")
    print("📊 Class distribution:")
    class_dist = df['Class Index'].value_counts().sort_index()
    print(class_dist)
    
    # فحص عدم التوازن
    total = len(df)
    for class_id, count in class_dist.items():
        percentage = (count / total) * 100
        print(f"   Class {class_id}: {count} samples ({percentage:.1f}%)")
    
    # إضافة بيانات إضافية للفئات الضعيفة
    print("\n🔧 Adding synthetic data for underrepresented classes...")
    
    # بيانات إضافية للتكنولوجيا
    tech_texts = [
        "Apple released new iPhone with advanced features",
        "Google announced new AI technology",
        "Microsoft launched new software update",
        "Samsung unveiled new smartphone",
        "Tesla introduced new electric vehicle",
        "Facebook developed new social media features",
        "Amazon launched new cloud services",
        "Netflix updated streaming platform",
        "Uber released new ride-sharing app",
        "Twitter updated social media interface"
    ]
    
    # بيانات إضافية للرياضة
    sports_texts = [
        "Football team won the championship match",
        "Basketball player scored winning points",
        "Soccer team qualified for finals",
        "Tennis player won grand slam",
        "Baseball team hit home run",
        "Olympic athlete broke world record",
        "Swimming competition held at pool",
        "Golf tournament finished with playoff",
        "Hockey team scored winning goal",
        "Volleyball match went to five sets"
    ]
    
    # بيانات إضافية للسياسة
    politics_texts = [
        "President announced new government policy",
        "Congress passed new legislation",
        "Senate approved budget bill",
        "Prime Minister held cabinet meeting",
        "Parliament debated new law",
        "Election results showed clear victory",
        "Minister announced new regulations",
        "Government launched new initiative",
        "Political party won majority votes",
        "Diplomatic meeting between countries"
    ]
    
    # بيانات إضافية للصحة
    health_texts = [
        "Doctors recommend regular exercise",
        "Medical research shows treatment benefits",
        "Hospital announced new health program",
        "Pharmaceutical company developed new drug",
        "Health department issued new guidelines",
        "Medical study published in journal",
        "Healthcare workers provided treatment",
        "Clinical trial showed positive results",
        "Medical device approved by FDA",
        "Health insurance covered new treatment"
    ]
    
    # إضافة البيانات الجديدة
    new_data = []
    
    # إضافة بيانات التكنولوجيا (Class 3)
    for text in tech_texts:
        new_data.append({
            'Class Index': 3,
            'text': text,
            'cleaned_text': clean_text(text)
        })
    
    # إضافة بيانات الرياضة (Class 2)
    for text in sports_texts:
        new_data.append({
            'Class Index': 2,
            'text': text,
            'cleaned_text': clean_text(text)
        })
    
    # إضافة بيانات السياسة (Class 1)
    for text in politics_texts:
        new_data.append({
            'Class Index': 1,
            'text': text,
            'cleaned_text': clean_text(text)
        })
    
    # إضافة بيانات الصحة (Class 4)
    for text in health_texts:
        new_data.append({
            'Class Index': 4,
            'text': text,
            'cleaned_text': clean_text(text)
        })
    
    # دمج البيانات الجديدة
    new_df = pd.DataFrame(new_data)
    improved_df = pd.concat([df, new_df], ignore_index=True)
    
    print(f"📈 Improved dataset size: {len(improved_df)}")
    print("📊 New class distribution:")
    print(improved_df['Class Index'].value_counts().sort_index())
    
    # إعادة تدريب Word2Vec
    print("\n🔄 Retraining Word2Vec...")
    improved_df['tokens'] = improved_df['cleaned_text'].apply(lambda x: x.split())
    sentences = improved_df['tokens'].tolist()
    
    w2v_model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)
    w2v_model.save("models/word2vec_improved.model")
    
    # إنشاء المتجهات
    print("🔧 Creating document vectors...")
    X = np.array([document_vector(doc, w2v_model) for doc in improved_df['tokens']])
    y = improved_df['Class Index']
    
    # تقسيم البيانات
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # تدريب النموذج المحسن
    print("🎯 Training improved model...")
    improved_model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=10,
        random_state=42
    )
    improved_model.fit(X_train, y_train)
    
    # تقييم النموذج
    print("📊 Evaluating improved model...")
    y_pred = improved_model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    # حفظ النموذج المحسن
    joblib.dump(improved_model, 'models/lightgbm_improved_model.pkl')
    
    # اختبار النموذج المحسن
    print("\n🧪 Testing improved model...")
    test_texts = [
        "Apple just released the new iPhone with AI feature",
        "The football team won the championship",
        "The president announced new policies",
        "Doctors recommend exercise for health"
    ]
    
    for text in test_texts:
        cleaned = clean_text(text)
        tokens = cleaned.split()
        vec = document_vector(tokens, w2v_model)
        pred = improved_model.predict([vec])[0]
        probs = improved_model.predict_proba([vec])[0]
        
        print(f"\n📝 Text: '{text}'")
        print(f"🏷️ Prediction: {pred}")
        print(f"📊 Probabilities: {probs}")
    
    print("\n✅ Model improvement completed!")
    print("📁 New models saved:")
    print("   - models/word2vec_improved.model")
    print("   - models/lightgbm_improved_model.pkl")

if __name__ == "__main__":
    improve_model() 