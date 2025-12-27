#hashir\Scripts\activate
#streamlit run frontend.py  
import streamlit as st
from backend import preprocess_text, generate_bow

st.title("NLP Toolkit: Preprocessing & Bag of Words")
st.write("A combined tool for text preprocessing and generating Bag of Words representations.")

tab1, tab2 = st.tabs(["Text Preprocessing", "Bag of Words"])

with tab1:
    st.subheader("Text Preprocessing Tool")
    st.write("Enter text to preprocess with selected NLP operations.")

    raw_text = st.text_area(
        "Input Text",
        value="I am LOVING the NLP Class!!! But sometimes, it feels very confusing 123.",
        height=100
    )

    # --- New Section: Custom Preprocessing Options ---
    st.subheader("Custom Preprocessing Options")
    st.write("Select which preprocessing steps you want to apply:")

    apply_tokenize = st.checkbox("Tokenization", value=True)
    apply_lower = st.checkbox("Lowercasing", value=True)
    apply_stopwords = st.checkbox("Remove Stopwords", value=True)
    apply_stem = st.checkbox("Apply Stemming", value=True)
    apply_lemma = st.checkbox("Apply Lemmatization", value=True)
    apply_pos = st.checkbox("POS Tagging", value=True)

    if st.button("Preprocess", key="preprocess"):
        if raw_text.strip():
            # Use modified logic here based on selected options
            import nltk
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize
            from nltk.stem import PorterStemmer, WordNetLemmatizer
            from nltk import pos_tag

            tokens = [raw_text]
            if apply_tokenize:
                tokens = word_tokenize(raw_text)
            else:
                tokens = raw_text.split()  # simple split if no NLTK tokenization

            if apply_lower:
                tokens = [word.lower() for word in tokens]

            if apply_stopwords:
                stop_words = set(stopwords.words("english"))
                tokens = [word for word in tokens if word.isalpha() and word not in stop_words]

            if apply_stem:
                stemmer = PorterStemmer()
                stemmed_tokens = [stemmer.stem(word) for word in tokens]
            else:
                stemmed_tokens = tokens

            if apply_lemma:
                lemmatizer = WordNetLemmatizer()
                lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens]
            else:
                lemmatized_tokens = tokens

            if apply_pos:
                pos_tags = pos_tag(lemmatized_tokens)
            else:
                pos_tags = "POS Tagging not applied."

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Tokens")
                st.write(tokens)

                st.subheader("Stemmed Tokens")
                st.write(stemmed_tokens)

            with col2:
                st.subheader("Lemmatized Tokens")
                st.write(lemmatized_tokens)

                st.subheader("POS Tags")
                st.write(pos_tags)

        else:
            st.warning("Please enter some text.")

with tab2:
    st.subheader("Bag of Words Generator")
    st.write("Enter a corpus of sentences. Each sentence will be preprocessed (lemmatized) before generating BoW.")
    
    num_sentences = st.number_input("Number of sentences in corpus", min_value=1, max_value=10, value=2)
    corpus = []
    for i in range(num_sentences):
        sentence = st.text_input(
            f"Sentence {i+1}",
            value=f"I am loving the NLP class!" if i == 0 else "Sometimes it feels very confusing.",
            key=f"sentence_{i}"
        )
        corpus.append(sentence)
    
    if st.button("Generate BoW", key="bow"):
        if any(s.strip() for s in corpus):
            bow_result = generate_bow(corpus)
            
            st.subheader("Preprocessed Corpus (Lemmatized)")
            for i, proc in enumerate(bow_result["preprocessed_corpus"]):
                st.write(f"Doc {i+1}: {proc}")
            
            st.subheader("Vocabulary")
            st.write(bow_result["vocab"])
            
            st.subheader("Bag of Words Matrix")
            st.write(bow_result["bow_matrix"])
            
            st.subheader("BoW DataFrame")
            st.dataframe(bow_result["dataframe"])
            
            if st.checkbox("Show detailed preprocessing for each document"):
                for i, result in enumerate(bow_result["preprocessing_results"]):
                    with st.expander(f"Preprocessing Details for Doc {i+1}"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("Original Tokens:", result["original_tokens"])
                            st.write("Stemmed Tokens:", result["stemmed"])
                        with col2:
                            st.write("Lemmatized Tokens:", result["lemmatized"])
                            st.write("POS Tags:", result["pos_tags"])
        else:
            st.warning("Please enter at least one sentence.")