import re
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize

stop_words = set(stopwords.words("english")) - {"no", "not", "nor", "never"}


def clean_text(text):
    text = text.lower()
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = wordpunct_tokenize(text)
    return " ".join(word for word in words if word not in stop_words)
