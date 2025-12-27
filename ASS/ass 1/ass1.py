from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
# corpus
corpus = [
    "I am loving the NLP class!",
    "Sometimes it feels very confusing."
]
# Create CountVectorizer (Bag of Words)
vectorizer = CountVectorizer()
# Fit and transform corpus
X = vectorizer.fit_transform(corpus)
# Vocabulary (unique words)
vocab = vectorizer.get_feature_names_out()
print("Vocabulary:", vocab)
# Bag of Words matrix
bow = X.toarray()
print("\nBag of Words Matrix:\n", bow)
# table 
df = pd.DataFrame(bow, columns=vocab)
print("\nBOW DataFrame:\n")
print(df)


