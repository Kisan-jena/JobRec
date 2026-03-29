"""
Text Preprocessor - Cleans and normalizes text for NLP processing.
"""
import re
import string

# Common English stopwords (avoid nltk download dependency at import time)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re",
    "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
    "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
    "won", "wouldn",
}


def preprocess_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Clean and preprocess text:
    - Lowercase
    - Remove URLs
    - Remove emails
    - Remove special characters (keep alphanumeric and spaces)
    - Remove extra whitespace
    - Optionally remove stopwords
    """
    if not isinstance(text, str) or not text:
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Keep alphanumeric, spaces, and common punctuation
    text = re.sub(r"[^\w\s\-\+\#\.]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    if remove_stopwords:
        words = text.split()
        words = [w for w in words if w not in STOPWORDS and len(w) > 1]
        text = " ".join(words)

    return text


def preprocess_for_embedding(text: str) -> str:
    """
    Lighter preprocessing for embedding models.
    Sentence transformers work better with natural text.
    """
    if not isinstance(text, str) or not text:
        return ""

    # Remove HTML
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Truncate to reasonable length (model has 256 token limit effectively)
    words = text.split()
    if len(words) > 200:
        text = " ".join(words[:200])

    return text
