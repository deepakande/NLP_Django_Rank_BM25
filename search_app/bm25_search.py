import os
import nltk
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi
import numpy as np

nltk.download('punkt')

# Load all documents from data folder
def load_documents():
    docs = []
    folder = os.path.join(os.path.dirname(__file__), '../data')
    for file_name in os.listdir(folder):
        if file_name.endswith('.txt'):
            with open(os.path.join(folder, file_name), 'r', encoding='utf-8') as f:
                lines = f.read().splitlines()
                # Store only the content after the first line
                docs.append("\n".join(lines[1:]))
    return docs

# Preprocess documents
documents = load_documents()
tokenized_docs = [word_tokenize(doc.lower()) for doc in documents]

# Create BM25 model
bm25 = BM25Okapi(tokenized_docs)

# Search function (return only top_n documents, no scores)
def search(query, top_n=1):
    tokenized_query = word_tokenize(query.lower())
    scores = bm25.get_scores(tokenized_query)
    ranked_indices = np.argsort(scores)[::-1][:top_n]
    return [documents[i] for i in ranked_indices]
