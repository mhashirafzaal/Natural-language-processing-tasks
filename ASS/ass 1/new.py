
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

nltk.download("punkt")
nltk.download("punkt_tab")   
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger")
nltk.download("averaged_perceptron_tagger_eng")  
nltk.download("wordnet")
nltk.download("omw-1.4")

def preprocess_text(text):
    tokens = word_tokenize(text) #tokenization
    tokens = [word.lower() for word in tokens] # Lowercasing
    stop_words = set(stopwords.words("english")) #Remove stopwords, punctuation, and numbers
    tokens = [word for word in tokens if word.isalpha() and word not in stop_words]
    stemmer = PorterStemmer()  # Stemming
    stemmed_tokens = [stemmer.stem(word) for word in tokens]
    lemmatizer = WordNetLemmatizer() # Lemmatization
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens]
    pos_tags = pos_tag(lemmatized_tokens) # POS tagging (on lemmatized tokens)

    # Return all results
    return {
        "original_tokens": tokens,
        "stemmed": stemmed_tokens,
        "lemmatized": lemmatized_tokens,
        "pos_tags": pos_tags
    }

raw_text = "I am LOVING the NLP Class!!! But sometimes, it feels very confusing 123."

result = preprocess_text(raw_text)

print("Original Tokens:", result["original_tokens"])
print("Stemmed Tokens:", result["stemmed"])
print("Lemmatized Tokens:", result["lemmatized"])
print("POS Tags:", result["pos_tags"])
