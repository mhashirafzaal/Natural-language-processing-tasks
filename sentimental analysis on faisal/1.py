import nltk
from nltk.classify import NaiveBayesClassifier
from nltk.tokenize import word_tokenize

# Download resources (run once)
nltk.download('punkt')

# -----------------------------
#  EXPANDED TRAINING DATA
# -----------------------------
training_data = [
    # Positive
    ("Faisal is a good student", "positive"),
    ("Faisal did a great job today", "positive"),
    ("Faisal is very hardworking", "positive"),
    ("I am happy with Faisal's performance", "positive"),
    ("Faisal completed all tasks on time", "positive"),
    ("Faisal behaved very well", "positive"),
    ("Faisal is improving day by day", "positive"),
    ("Faisal participates actively in class", "positive"),
    ("Faisal helps other students", "positive"),
    ("Faisal's work is excellent", "positive"),
    ("Faisal is disciplined and polite", "positive"),
    ("Faisal shows great interest in studies", "positive"),
    ("Faisal listens carefully", "positive"),
    ("Faisal has a positive attitude", "positive"),
    ("Faisal submitted a high-quality assignment", "positive"),

    # Negative
    ("Faisal is lazy", "negative"),
    ("Faisal did a bad job", "negative"),
    ("I am disappointed with Faisal", "negative"),
    ("Faisal misbehaved in class", "negative"),
    ("Faisal is not performing well", "negative"),
    ("Faisal is careless about studies", "negative"),
    ("Faisal did not complete the work", "negative"),
    ("Faisal was disturbing others", "negative"),
    ("Faisal failed the test", "negative"),
    ("Faisal is very slow in class", "negative"),
    ("Faisal needs to improve his discipline", "negative"),
    ("Faisal does not listen to instructions", "negative"),
    ("Faisal is rude sometimes", "negative"),
    ("Faisal submitted poor quality work", "negative"),
    ("Faisal wastes time in class", "negative"),

    # Neutral
    ("Faisal was present today", "neutral"),
    ("Faisal submitted the assignment", "neutral"),
    ("Faisal came to school on time", "neutral"),
    ("Faisal answered the roll call", "neutral"),
    ("Faisal asked a question", "neutral"),
    ("Faisal worked in the group", "neutral"),
    ("Faisal attended the lecture", "neutral"),
    ("Faisal wrote notes in class", "neutral"),
    ("Faisal moved to another section", "neutral"),
    ("Faisal talked to the teacher", "neutral"),
    ("Faisal participated in activity", "neutral"),
    ("Faisal was sitting quietly", "neutral"),
    ("Faisal joined late", "neutral"),
    ("Faisal shared his book", "neutral"),
    ("Faisal was walking in the corridor", "neutral")
]

# Convert sentences into features
def extract_features(words):
    return {word: True for word in words}

training_features = [(extract_features(word_tokenize(text.lower())), label)
                     for (text, label) in training_data]

# Train classifier
classifier = NaiveBayesClassifier.train(training_features)

# -----------------------------
#   TAKE 10 USER COMMENTS
# -----------------------------
comments = []
print("Enter 10 comments about Faisal:")
for i in range(10):
    comment = input(f"Comment #{i+1}: ")
    comments.append(comment)

results = []

for c in comments:
    words = word_tokenize(c.lower())
    features = extract_features(words)
    sentiment = classifier.classify(features)
    results.append((c, sentiment))

# Save results to file
with open("faisal_naivebayes_sentiment.txt", "w", encoding="utf-8") as file:
    file.write("Naive Bayes Sentiment Analysis for Faisal\n")
    file.write("----------------------------------------\n\n")
    for comment, sentiment in results:
        file.write(f"Comment: {comment}\n")
        file.write(f"Predicted Sentiment: {sentiment}\n\n")

# Print results
print("\nResults:")
for comment, sentiment in results:
    print(f"{comment} --> {sentiment}")

print("\nSaved to file 'faisal_naivebayes_sentiment.txt'")
