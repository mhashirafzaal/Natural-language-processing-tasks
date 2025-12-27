import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd

# -----------------------------
# 📦 Download NLTK dependencies
# -----------------------------
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# -----------------------------------------------------------
# 🧩 Function: Text Preprocessing (with user-controlled steps)
# -----------------------------------------------------------
def preprocess_text(
    text,
    apply_tokenize=True,
    apply_lower=True,
    apply_stopwords=True,
    apply_stem=True,
    apply_lemma=True,
    apply_pos=True
):
    """
    Improved version:
    Only runs the steps the user selected.
    Each step is independent — if you only select Lemmatization,
    it won’t execute stopword removal, stemming, or POS tagging.
    """

    # --- Start with original text ---
    base_tokens = word_tokenize(text) if apply_tokenize else text.split()

    # Apply lowercasing if selected
    if apply_lower:
        base_tokens = [word.lower() for word in base_tokens]

    # Initialize all results as empty lists (for clarity)
    tokens = base_tokens[:]
    stemmed_tokens = []
    lemmatized_tokens = []
    pos_tags = []

    # Stopword removal
    if apply_stopwords:
        stop_words = set(stopwords.words("english"))
        tokens = [word for word in tokens if word.isalpha() and word not in stop_words]

    # Stemming
    if apply_stem:
        stemmer = PorterStemmer()
        stemmed_tokens = [stemmer.stem(word) for word in tokens]
    else:
        stemmed_tokens = tokens

    # Lemmatization
    if apply_lemma:
        lemmatizer = WordNetLemmatizer()
        lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens]
    else:
        lemmatized_tokens = tokens

    # POS Tagging
    if apply_pos:
        pos_tags = pos_tag(lemmatized_tokens)
    else:
        pos_tags = "POS Tagging not applied."

    # Final result
    return {
        "original_tokens": base_tokens,
        "stemmed": stemmed_tokens,
        "lemmatized": lemmatized_tokens,
        "pos_tags": pos_tags
    }


# ------------------------------------------------------
# 🧮 Function: Generate Bag of Words from a given corpus
# ------------------------------------------------------
def generate_bow(corpus):
    """
    Generates a Bag of Words (BoW) model for the given corpus.
    Each sentence is preprocessed using lemmatization by default.
    Returns vocabulary, matrix, and a DataFrame for visualization.
    """

    preprocessed_corpus = []
    preprocessing_results = []

    for doc in corpus:
        # Use lemmatization by default for BoW preprocessing
        result = preprocess_text(
            doc,
            apply_tokenize=True,
            apply_lower=True,
            apply_stopwords=True,
            apply_stem=False,
            apply_lemma=True,
            apply_pos=False
        )

        preprocessed_doc = ' '.join(result["lemmatized"])
        preprocessed_corpus.append(preprocessed_doc)
        preprocessing_results.append(result)

    # Create BoW using CountVectorizer
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(preprocessed_corpus)
    vocab = vectorizer.get_feature_names_out()
    bow = X.toarray()

    df = pd.DataFrame(bow, columns=vocab, index=[f"Doc {i+1}" for i in range(len(corpus))])

    return {
        "preprocessed_corpus": preprocessed_corpus,
        "preprocessing_results": preprocessing_results,
        "vocab": vocab,
        "bow_matrix": bow,
        "dataframe": df
    }


# -----------------------------------------
# 🧪 Example usage for testing (optional)
# -----------------------------------------
if __name__ == "_main_":
    raw_text = "I am LOVING the NLP Class!!! But sometimes, it feels very confusing 123."

    result = preprocess_text(
        raw_text,
        apply_tokenize=True,
        apply_lower=True,
        apply_stopwords=True,
        apply_stem=True,
        apply_lemma=True,
        apply_pos=True
    )

    print("Original Tokens:", result["original_tokens"])
    print("Stemmed Tokens:", result["stemmed"])
    print("Lemmatized Tokens:", result["lemmatized"])
    print("POS Tags:", result["pos_tags"])

    corpus = [
        "I am loving the NLP class!",
        "Sometimes it feels very confusing."
    ]
    bow_result = generate_bow(corpus)
    print("\nPreprocessed Corpus:", bow_result["preprocessed_corpus"])
    print("Vocabulary:", bow_result["vocab"])
    print("Bag of Words Matrix:\n", bow_result["bow_matrix"])
    print("BOW DataFrame:\n")
    print(bow_result["dataframe"])