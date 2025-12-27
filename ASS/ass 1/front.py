import tkinter as tk
from tkinter import scrolledtext
from ttkbootstrap import Style, ttk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

# Download NLTK data (run once)
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)

# -------------------- Helper Function for POS --------------------
def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

# -------------------- Preprocessing Function --------------------
def preprocess_text(text, options):
    tokens = word_tokenize(text)
    output = {}

    if options["lowercase"]:
        tokens = [word.lower() for word in tokens]
        output["Lowercase Tokens"] = tokens

    if options["remove_stopwords"]:
        stop_words = set(stopwords.words("english"))
        tokens = [word for word in tokens if word.isalpha() and word not in stop_words]
        output["Stopwords Removed"] = tokens

    if options["stemming"]:
        stemmer = PorterStemmer()
        stemmed_tokens = [stemmer.stem(word) for word in tokens]
        output["Stemmed Tokens"] = stemmed_tokens

    if options["lemmatization"]:
        lemmatizer = WordNetLemmatizer()
        pos_tags = pos_tag(tokens)
        lemmatized_tokens = [
            lemmatizer.lemmatize(word, get_wordnet_pos(tag))
            for word, tag in pos_tags
        ]
        output["Lemmatized Tokens"] = lemmatized_tokens
        tokens = lemmatized_tokens

    if options["pos"]:
        pos_tags = pos_tag(tokens)
        output["POS Tags"] = pos_tags

    if options["bow"]:
        vectorizer_bow = CountVectorizer()
        X_bow = vectorizer_bow.fit_transform([" ".join(tokens)])
        vocab_bow = vectorizer_bow.get_feature_names_out()
        output["Bag of Words Vocabulary"] = vocab_bow.tolist()
        output["BOW Matrix"] = X_bow.toarray().tolist()

    if options["tfidf"]:
        vectorizer_tfidf = TfidfVectorizer()
        X_tfidf = vectorizer_tfidf.fit_transform([" ".join(tokens)])
        vocab_tfidf = vectorizer_tfidf.get_feature_names_out()
        output["TF-IDF Vocabulary"] = vocab_tfidf.tolist()
        output["TF-IDF Matrix"] = X_tfidf.toarray().tolist()

    return output


# -------------------- GUI SETUP --------------------
root = tk.Tk()
root.title(" NLP Preprocessing")
root.geometry("1000x650")

style = Style(theme="darkly")
style.configure("TLabel", font=("Segoe UI", 10))
style.configure("TButton", font=("Segoe UI", 10, "bold"))
style.configure("TCheckbutton", font=("Segoe UI", 10))

title_label = ttk.Label(
    root,
    text=" NLP Preprocessing",
    font=("Segoe UI", 18, "bold"),
    foreground="#b57eff"
)
title_label.pack(pady=10)

main_frame = ttk.Frame(root)
main_frame.pack(fill="both", expand=True, padx=15, pady=10)

left_frame = ttk.Frame(main_frame)
left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

right_frame = ttk.Frame(main_frame)
right_frame.pack(side="right", fill="both", expand=True)

# ----------- Left Section (Input + Options) -----------
input_frame = ttk.Labelframe(left_frame, text="Input Text Corpus", padding=10)
input_frame.pack(fill="both", expand=False, pady=(0, 10))

text_box = scrolledtext.ScrolledText(
    input_frame,
    wrap=tk.WORD,
    height=8,
    font=("Consolas", 10),
    bg="#222",
    fg="#ddd",
    insertbackground="white"
)
text_box.pack(fill="both", expand=True)

# Preprocessing Steps
options_frame = ttk.Labelframe(left_frame, text="Preprocessing Steps", padding=10)
options_frame.pack(fill="both", expand=True)

option_vars = {
    "lowercase": tk.BooleanVar(value=True),
    "remove_stopwords": tk.BooleanVar(value=True),
    "stemming": tk.BooleanVar(),
    "lemmatization": tk.BooleanVar(),
    "pos": tk.BooleanVar(),
    "bow": tk.BooleanVar(),
    "tfidf": tk.BooleanVar(),
}

row = 0
col = 0
for i, (key, var) in enumerate(option_vars.items()):
    ttk.Checkbutton(
        options_frame, text=key.replace("_", " ").title(), variable=var
    ).grid(row=row, column=col, padx=10, pady=5, sticky="w")
    col += 1
    if col > 2:
        col = 0
        row += 1

# ----------- Right Section (Results) -----------
output_frame = ttk.Labelframe(right_frame, text="Results", padding=10)
output_frame.pack(fill="both", expand=True)

output_box = scrolledtext.ScrolledText(
    output_frame,
    wrap=tk.WORD,
    font=("Consolas", 10),
    bg="#1e1e1e",
    fg="#eaeaea",
    insertbackground="white"
)
output_box.pack(fill="both", expand=True)

# ----------- Button Actions -----------
def show_results():
    text = text_box.get("1.0", tk.END).strip()
    output_box.delete("1.0", tk.END)
    if not text:
        output_box.insert(tk.END, "⚠ Please enter some text.\n")
        return

    selected_options = {k: v.get() for k, v in option_vars.items()}
    if not any(selected_options.values()):
        output_box.insert(tk.END, "⚠ Please select at least one preprocessing step.\n")
        return

    result = preprocess_text(text, selected_options)
    for key, value in result.items():
        output_box.insert(tk.END, f"\n🔹 {key}:\n{value}\n")

def clear_text():
    text_box.delete("1.0", tk.END)
    output_box.delete("1.0", tk.END)

# ----------- Buttons (Bottom Center) -----------
button_frame = ttk.Frame(root)
button_frame.pack(pady=10)

run_button = ttk.Button(
    button_frame,
    text="Run Processing",
    bootstyle="primary-outline",
    width=18,
    command=show_results
)
run_button.grid(row=0, column=0, padx=10)

clear_button = ttk.Button(
    button_frame,
    text="Clear Text",
    bootstyle="secondary-outline",
    width=18,
    command=clear_text
)
clear_button.grid(row=0, column=1, padx=10)

root.mainloop()