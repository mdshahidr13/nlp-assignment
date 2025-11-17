"""
N-gram Language Model for Cricket Commentary
Implements bigram and trigram models with Laplace smoothing.
"""

from collections import defaultdict, Counter
from typing import List, Tuple, Dict, Optional
import pandas as pd
import pickle
import os


class NGramModel:
    """N-gram language model with optional Laplace smoothing."""
    
    def __init__(self, n: int = 2, smoothing: bool = False):
        """
        Initialize n-gram model.
        
        Args:
            n: N-gram order (2 for bigram, 3 for trigram)
            smoothing: Whether to apply Laplace (add-one) smoothing
        """
        self.n = n
        self.smoothing = smoothing
        
        # For bigrams
        self.bigram_counts = defaultdict(Counter)  # {w1: {w2: count}}
        self.unigram_counts = Counter()  # {w: count}
        
        # For trigrams
        self.trigram_counts = {}  # {(w1,w2): {w3: count}}
        self.bigram_context_counts = Counter()  # {(w1,w2): count}
        
        self.vocabulary = set()
        self.vocab_size = 0
        
    def train(self, sentences: List[str]) -> None:
        """
        Train the n-gram model on a corpus.
        
        Args:
            sentences: List of preprocessed sentences
        """
        print(f"Training {self.n}-gram model...")
        
        for sentence in sentences:
            tokens = sentence.split()
            
            # Add special start/end tokens
            tokens = ['<START>'] * (self.n - 1) + tokens + ['<END>']
            
            # Update vocabulary
            self.vocabulary.update(tokens)
            
            # Count unigrams
            for token in tokens:
                self.unigram_counts[token] += 1
            
            # Count bigrams
            for i in range(len(tokens) - 1):
                w1, w2 = tokens[i], tokens[i + 1]
                self.bigram_counts[w1][w2] += 1
            
            # Count trigrams (if n=3)
            if self.n >= 3:
                for i in range(len(tokens) - 2):
                    w1, w2, w3 = tokens[i], tokens[i + 1], tokens[i + 2]
                    context = (w1, w2)
                    if context not in self.trigram_counts:
                        self.trigram_counts[context] = {}
                    if w3 not in self.trigram_counts[context]:
                        self.trigram_counts[context][w3] = 0
                    self.trigram_counts[context][w3] += 1
                    self.bigram_context_counts[context] += 1
        
        self.vocab_size = len(self.vocabulary)
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Unique unigrams: {len(self.unigram_counts)}")
        print(f"Unique bigram contexts: {len(self.bigram_counts)}")
        if self.n >= 3:
            print(f"Unique trigram contexts: {len(self.trigram_counts)}")
    
    def get_bigram_probability(self, w1: str, w2: str) -> float:
        """
        Calculate P(w2 | w1) for bigram model.
        
        Args:
            w1: Previous word
            w2: Current word
            
        Returns:
            Conditional probability
        """
        w1_lower = w1.lower()
        w2_lower = w2.lower()
        
        if self.smoothing:
            # Laplace smoothing: P(w2|w1) = (count(w1,w2) + 1) / (count(w1) + V)
            numerator = self.bigram_counts[w1_lower][w2_lower] + 1
            denominator = sum(self.bigram_counts[w1_lower].values()) + self.vocab_size
        else:
            # MLE: P(w2|w1) = count(w1,w2) / count(w1)
            numerator = self.bigram_counts[w1_lower][w2_lower]
            denominator = sum(self.bigram_counts[w1_lower].values())
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator
    
    def get_trigram_probability(self, w1: str, w2: str, w3: str) -> float:
        """
        Calculate P(w3 | w1, w2) for trigram model.
        
        Args:
            w1: Two words back
            w2: Previous word
            w3: Current word
            
        Returns:
            Conditional probability
        """
        w1_lower = w1.lower()
        w2_lower = w2.lower()
        w3_lower = w3.lower()
        
        context = (w1_lower, w2_lower)
        
        if self.smoothing:
            # Laplace smoothing: P(w3|w1,w2) = (count(w1,w2,w3) + 1) / (count(w1,w2) + V)
            count = self.trigram_counts.get(context, {}).get(w3_lower, 0)
            numerator = count + 1
            denominator = self.bigram_context_counts[context] + self.vocab_size
        else:
            # MLE: P(w3|w1,w2) = count(w1,w2,w3) / count(w1,w2)
            count = self.trigram_counts.get(context, {}).get(w3_lower, 0)
            numerator = count
            denominator = self.bigram_context_counts[context]
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator
    
    def suggest_next(self, previous_text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Suggest next words given previous context.
        
        Args:
            previous_text: Previous word(s)
            top_k: Number of suggestions to return
            
        Returns:
            List of (word, probability) tuples sorted by probability
        """
        tokens = previous_text.lower().split()
        
        if len(tokens) == 0:
            return []
        
        candidates = []
        
        if self.n == 2:
            # Bigram: use last word as context
            w1 = tokens[-1]
            
            if w1 not in self.bigram_counts and not self.smoothing:
                return []
            
            # Get all possible next words
            for w2 in self.vocabulary:
                if w2 not in ['<START>', '<END>']:
                    prob = self.get_bigram_probability(w1, w2)
                    if prob > 0:
                        candidates.append((w2, prob))
        
        elif self.n == 3:
            # Trigram: use last two words as context
            if len(tokens) == 1:
                # Fall back to bigram
                w1 = tokens[0]
                for w2 in self.vocabulary:
                    if w2 not in ['<START>', '<END>']:
                        prob = self.get_bigram_probability(w1, w2)
                        if prob > 0:
                            candidates.append((w2, prob))
            else:
                # Use trigram
                w1, w2 = tokens[-2], tokens[-1]
                context = (w1, w2)
                
                if context not in self.trigram_counts and not self.smoothing:
                    return []
                
                for w3 in self.vocabulary:
                    if w3 not in ['<START>', '<END>']:
                        prob = self.get_trigram_probability(w1, w2, w3)
                        if prob > 0:
                            candidates.append((w3, prob))
        
        # Sort by probability (descending) and return top-k
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]
    
    def get_ngram_counts_view(self, previous_text: str, top_k: int = 10) -> pd.DataFrame:
        """
        Get a DataFrame view of n-gram counts for debugging.
        
        Args:
            previous_text: Previous word(s)
            top_k: Number of top n-grams to show
            
        Returns:
            DataFrame with n-gram counts
        """
        tokens = previous_text.lower().split()
        
        if len(tokens) == 0:
            return pd.DataFrame()
        
        data = []
        
        if self.n == 2:
            w1 = tokens[-1]
            for w2, count in self.bigram_counts[w1].most_common(top_k):
                total = sum(self.bigram_counts[w1].values())
                prob = count / total if total > 0 else 0
                data.append({
                    'n-gram': f"{w1} {w2}",
                    'count': count,
                    'probability': f"{prob:.4f}"
                })
        
        elif self.n == 3 and len(tokens) >= 2:
            w1, w2 = tokens[-2], tokens[-1]
            context = (w1, w2)
            
            if context in self.trigram_counts:
                total = self.bigram_context_counts[context]
                for w3, count in sorted(self.trigram_counts[context].items(), 
                                       key=lambda x: x[1], reverse=True)[:top_k]:
                    prob = count / total if total > 0 else 0
                    data.append({
                        'n-gram': f"{w1} {w2} {w3}",
                        'count': count,
                        'probability': f"{prob:.4f}"
                    })
        
        return pd.DataFrame(data)
    
    def save(self, filepath: str) -> None:
        """Save model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model saved to {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'NGramModel':
        """Load model from file."""
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"Model loaded from {filepath}")
        return model


def build_models(corpus_path: str, save_dir: str = "models") -> Tuple[NGramModel, NGramModel]:
    """
    Build bigram and trigram models from corpus.
    
    Args:
        corpus_path: Path to corpus file
        save_dir: Directory to save models
        
    Returns:
        Tuple of (bigram_model, trigram_model)
    """
    # Load corpus
    print(f"Loading corpus from {corpus_path}...")
    with open(corpus_path, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(sentences)} sentences")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Build bigram model
    print("\n" + "="*50)
    print("Building BIGRAM model...")
    print("="*50)
    bigram_model = NGramModel(n=2, smoothing=False)
    bigram_model.train(sentences)
    bigram_model.save(os.path.join(save_dir, "bigram_model.pkl"))
    
    # Build trigram model
    print("\n" + "="*50)
    print("Building TRIGRAM model...")
    print("="*50)
    trigram_model = NGramModel(n=3, smoothing=False)
    trigram_model.train(sentences)
    trigram_model.save(os.path.join(save_dir, "trigram_model.pkl"))
    
    return bigram_model, trigram_model


if __name__ == "__main__":
    # Build models from corpus
    corpus_file = "data/corpus.txt"
    
    if not os.path.exists(corpus_file):
        print(f"Error: {corpus_file} not found. Please run data_prep.py first.")
    else:
        bigram, trigram = build_models(corpus_file)
        
        # Test predictions
        print("\n" + "="*50)
        print("TESTING PREDICTIONS")
        print("="*50)
        
        test_inputs = ["he hits", "in the", "ball to"]
        
        for test_input in test_inputs:
            print(f"\nInput: '{test_input}'")
            
            print("\nBigram suggestions:")
            bigram_suggestions = bigram.suggest_next(test_input, top_k=5)
            for word, prob in bigram_suggestions:
                print(f"  {word}: {prob:.3f}")
            
            print("\nTrigram suggestions:")
            trigram_suggestions = trigram.suggest_next(test_input, top_k=5)
            for word, prob in trigram_suggestions:
                print(f"  {word}: {prob:.3f}")
