"""
Data Preprocessing for Cricket Commentary N-gram Model
Extracts and cleans commentary text from CSV files.
"""

import pandas as pd
import re
import os
from typing import List


def extract_commentary(csv_path: str) -> List[str]:
    """
    Extract commentary text from CSV file.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        List of commentary strings
    """
    df = pd.read_csv(csv_path, header=0)
    commentaries = []
    
    for _, row in df.iterrows():
        text = row['rows']
        # Extract commentary after "commentary" keyword
        if 'commentary' in text:
            # Split by 'commentary' and take everything after it
            parts = text.split('commentary', 1)
            if len(parts) > 1:
                commentary = parts[1].strip()
                # Remove HTML tags like <b>, </b>
                commentary = re.sub(r'<[^>]+>', '', commentary)
                if commentary:
                    commentaries.append(commentary)
    
    return commentaries


def preprocess_text(text: str) -> str:
    """
    Preprocess a single text string.
    
    Steps:
    - Lowercase
    - Remove punctuation except periods (for sentence splitting)
    - Strip extra whitespace
    
    Args:
        text: Input text string
        
    Returns:
        Preprocessed text
    """
    # Lowercase
    text = text.lower()
    
    # Remove special characters but keep periods and spaces
    # Remove commas, exclamation marks, question marks, etc.
    text = re.sub(r'[^\w\s.]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using periods.
    
    Args:
        text: Input text
        
    Returns:
        List of sentences
    """
    # Split by period and filter empty strings
    sentences = [s.strip() for s in text.split('.') if s.strip()]
    return sentences


def tokenize(sentence: str) -> List[str]:
    """
    Tokenize sentence into words.
    
    Args:
        sentence: Input sentence
        
    Returns:
        List of tokens
    """
    return sentence.split()


def process_all_files(train_path: str, test_path: str, val_path: str, 
                     output_path: str, example_output_path: str,
                     example_limit: int = 200) -> None:
    """
    Process all CSV files and save cleaned sentences.
    
    Args:
        train_path: Path to training CSV
        test_path: Path to test CSV
        val_path: Path to validation CSV
        output_path: Path to save full corpus
        example_output_path: Path to save example corpus
        example_limit: Number of example sentences
    """
    print("Extracting commentary from CSV files...")
    
    # Extract from all files
    train_commentaries = extract_commentary(train_path)
    test_commentaries = extract_commentary(test_path)
    val_commentaries = extract_commentary(val_path)
    
    print(f"Extracted {len(train_commentaries)} from train.csv")
    print(f"Extracted {len(test_commentaries)} from test.csv")
    print(f"Extracted {len(val_commentaries)} from validation.csv")
    
    # Combine all commentaries
    all_commentaries = train_commentaries + test_commentaries + val_commentaries
    print(f"Total commentaries: {len(all_commentaries)}")
    
    # Preprocess and split into sentences
    all_sentences = []
    for commentary in all_commentaries:
        preprocessed = preprocess_text(commentary)
        sentences = split_into_sentences(preprocessed)
        all_sentences.extend(sentences)
    
    print(f"Total sentences: {len(all_sentences)}")
    
    # Filter out very short sentences (less than 3 words)
    all_sentences = [s for s in all_sentences if len(tokenize(s)) >= 3]
    print(f"Sentences after filtering: {len(all_sentences)}")
    
    # Save full corpus
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for sentence in all_sentences:
            f.write(sentence + '\n')
    print(f"Saved full corpus to {output_path}")
    
    # Save example corpus (first N sentences)
    example_sentences = all_sentences[:example_limit]
    with open(example_output_path, 'w', encoding='utf-8') as f:
        for sentence in example_sentences:
            f.write(sentence + '\n')
    print(f"Saved {len(example_sentences)} example sentences to {example_output_path}")


def load_corpus(corpus_path: str) -> List[str]:
    """
    Load corpus from file.
    
    Args:
        corpus_path: Path to corpus file
        
    Returns:
        List of sentences
    """
    with open(corpus_path, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    return sentences


if __name__ == "__main__":
    # File paths
    train_csv = "train.csv"
    test_csv = "test.csv"
    val_csv = "validation.csv"
    
    output_corpus = "data/corpus.txt"
    example_corpus = "data/example_corpus.txt"
    
    # Process all files
    process_all_files(
        train_csv, 
        test_csv, 
        val_csv, 
        output_corpus, 
        example_corpus,
        example_limit=200
    )
    
    print("\nPreprocessing complete!")
    print(f"Full corpus: {output_corpus}")
    print(f"Example corpus: {example_corpus}")
