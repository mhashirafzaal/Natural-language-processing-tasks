x = "The University of Faisalabad is a private institute. imparting high quality higher education at undergraduate. graduate and postgraduate level."
from nltk.tokenize import word_tokenize, sent_tokenize
w = word_tokenize(x)
import nltk
nltk.download('averaged_perceptron_tagger')
print(word_tokenize(x))
print(sent_tokenize(x))
from nltk.tag import pos_tag
p = pos_tag(w)
nltk.download('averaged_perceptron_tagger')