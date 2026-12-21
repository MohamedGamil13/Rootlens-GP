import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize


class TfidfEmbedder:
    """Zero-download TF-IDF embedder combining word and char n-grams with L2 normalization."""

    def __init__(self, word_ngram_range=(1, 2), char_ngram_range=(3, 5), max_features=8000):
        self.word_ngram_range = tuple(word_ngram_range)
        self.char_ngram_range = tuple(char_ngram_range)
        self.max_features = int(max_features)
        self.vectorizer = FeatureUnion([
            ('word', TfidfVectorizer(
                ngram_range=self.word_ngram_range,
                lowercase=True,
                sublinear_tf=True,
                max_features=self.max_features,
                token_pattern=r'(?u)\b[a-zA-Z0-9_-]+\b',
            )),
            ('char', TfidfVectorizer(
                analyzer='char_wb',
                ngram_range=self.char_ngram_range,
                lowercase=True,
                sublinear_tf=True,
                max_features=self.max_features,
            )),
        ])
        self._fitted = False

    def fit(self, texts):
        clean = [str(t).strip() for t in texts if str(t).strip()]
        if not clean:
            clean = ['empty']
        self.vectorizer.fit(clean)
        self._fitted = True
        return self

    def transform(self, texts) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('TfidfEmbedder must be fitted before transform().')
        if isinstance(texts, str):
            texts = [texts]
        clean = [str(t).strip() or 'empty' for t in texts]
        mat = self.vectorizer.transform(clean).astype(np.float32)
        mat = normalize(mat, norm='l2', axis=1, copy=False)
        return mat.toarray()

    def fit_transform(self, texts) -> np.ndarray:
        self.fit(texts)
        return self.transform(texts)

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str) -> 'TfidfEmbedder':
        with open(filepath, 'rb') as f:
            return pickle.load(f)
