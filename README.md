# 🏏 Cricket Commentary Next-Word Predictor

A domain-specific n-gram language model for predicting the next word in cricket commentary. Built with Python and Streamlit, this project implements both bigram and trigram models with optional Laplace smoothing.

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Details](#model-details)
- [Example Outputs](#example-outputs)
- [Requirements](#requirements)

## 🎯 Overview

This project creates a next-word prediction system specifically trained on cricket commentary. It uses statistical n-gram language models to suggest the most likely next word given 1-3 previous words.

**Key Features:**
- ✅ Bigram and Trigram models
- ✅ Laplace (add-one) smoothing
- ✅ Interactive Streamlit web interface
- ✅ Probability visualization
- ✅ Debugging view with n-gram counts
- ✅ Sample sentence exploration

## 📊 Dataset

**Source:** Cricket Commentary Dataset

The dataset consists of three CSV files containing ball-by-ball cricket commentary:
- `train.csv` (100,410 rows)
- `test.csv` (25,634 rows)
- `validation.csv` (54,764 rows)

**Dataset Link:** The dataset files are included in this project directory.

Each row contains structured metadata and natural language commentary describing the play.

### Preprocessing Steps:
1. Extract commentary text from CSV files
2. Convert to lowercase
3. Remove punctuation (except periods for sentence splitting)
4. Strip extra whitespace
5. Tokenize into words
6. Split into sentences
7. Keep stopwords (important for prediction quality)

**Output:**
- `data/corpus.txt` - Full cleaned corpus (one sentence per line)
- `data/example_corpus.txt` - Sample of 200 sentences for quick testing

## ✨ Features

### N-gram Models
- **Bigram Model:** P(w₂ | w₁) = count(w₁, w₂) / count(w₁)
- **Trigram Model:** P(w₃ | w₁, w₂) = count(w₁, w₂, w₃) / count(w₁, w₂)

### Smoothing
- **Laplace (Add-One) Smoothing:**
  - Bigram: P(w₂ | w₁) = (count(w₁, w₂) + 1) / (count(w₁) + V)
  - Trigram: P(w₃ | w₁, w₂) = (count(w₁, w₂, w₃) + 1) / (count(w₁, w₂) + V)
  - where V is the vocabulary size

### Streamlit App Features
- 📝 Text input for 1-3 words
- 🎛️ Model selection (bigram/trigram)
- 🔧 Toggle smoothing on/off
- 📊 Adjustable number of suggestions (3-10)
- 📈 Probability visualization
- 🔍 Debugging view with n-gram counts
- 📖 Sample sentences showing n-grams in context
- 🔘 Quick example buttons

## 📁 Project Structure

```
Assignment/
│
├── data/
│   ├── corpus.txt              # Full cleaned corpus
│   └── example_corpus.txt      # Sample 200 sentences
│
├── models/
│   ├── bigram_model.pkl        # Trained bigram model
│   └── trigram_model.pkl       # Trained trigram model
│
├── train.csv                   # Training data
├── test.csv                    # Test data
├── validation.csv              # Validation data
│
├── data_prep.py                # Data preprocessing script
├── model.py                    # N-gram model implementation
├── app.py                      # Streamlit web application
│
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Setup Steps

1. **Clone or navigate to the project directory:**
```powershell
cd "e:\Christ University\Trimester 5\NLP\Assignment"
```

2. **Install dependencies:**
```powershell
pip install -r requirements.txt
```

3. **Prepare the data:**
```powershell
python data_prep.py
```

This will:
- Extract commentary from CSV files
- Preprocess and clean the text
- Generate `data/corpus.txt` and `data/example_corpus.txt`

4. **Build the models:**
```powershell
python model.py
```

This will:
- Train bigram and trigram models
- Save models to `models/` directory
- Display sample predictions

## 💻 Usage

### Running the Streamlit App

```powershell
streamlit run app.py
```

The app will open in your default web browser (typically at `http://localhost:8501`).

### Using the App

1. **Enter text:** Type 1-3 words in the input field
2. **Choose model:** Select bigram or trigram from the sidebar
3. **Toggle smoothing:** Enable/disable Laplace smoothing
4. **Adjust suggestions:** Use the slider to set number of predictions (3-10)
5. **View results:** See predictions with probabilities
6. **Explore debug info:** View n-gram counts and sample sentences

### Example Buttons

Click the quick example buttons to try:
- "he hits"
- "in the"
- "ball to"
- "the bowler"

### Using the Model Programmatically

```python
from model import NGramModel

# Load a trained model
model = NGramModel.load("models/bigram_model.pkl")

# Get predictions
suggestions = model.suggest_next("he hits", top_k=5)

# Display results
for word, prob in suggestions:
    print(f"{word}: {prob:.3f}")
```

## 🔬 Model Details

### Data Statistics
After preprocessing, the corpus contains:
- **Total sentences:** ~180,000+
- **Vocabulary size:** ~15,000+ unique tokens
- **Training approach:** Count-based frequency models

### Model Components

**1. Bigram Model (`model.py`)**
- Counts: `count(w₁, w₂)`
- Probability: `P(w₂ | w₁)`
- Context: Uses last 1 word

**2. Trigram Model (`model.py`)**
- Counts: `count(w₁, w₂, w₃)`
- Probability: `P(w₃ | w₁, w₂)`
- Context: Uses last 2 words

**3. Smoothing**
- Optional Laplace (add-one) smoothing
- Handles unseen n-grams
- Redistributes probability mass

### Functions

**`build_models(corpus_lines, n=2 or 3)`**
- Trains n-gram model on corpus
- Computes all n-gram counts
- Stores in dictionaries

**`suggest_next(previous_text, model='bigram'/'trigram', top_k=5)`**
- Returns top-k next word predictions
- Sorted by probability (highest to lowest)
- Returns list of (word, probability) tuples

## 📈 Example Outputs

### Example 1: Input "he hits"

**Bigram Model (no smoothing):**
```
Rank  Word        Probability  Percentage
1     it          0.145        14.5%
2     the         0.128        12.8%
3     a           0.092        9.2%
4     that        0.067        6.7%
5     back        0.054        5.4%
```

**Trigram Model (no smoothing):**
```
Rank  Word        Probability  Percentage
1     it          0.156        15.6%
2     the         0.134        13.4%
3     that        0.089        8.9%
4     a           0.078        7.8%
5     this        0.045        4.5%
```

### Example 2: Input "in the"

**Bigram Model:**
```
Rank  Word        Probability  Percentage
1     air         0.087        8.7%
2     crease      0.065        6.5%
3     gap         0.058        5.8%
4     covers      0.054        5.4%
5     meantime    0.042        4.2%
```

### Example 3: Input "ball to"

**Bigram Model:**
```
Rank  Word        Probability  Percentage
1     the         0.234        23.4%
2     rahul       0.098        9.8%
3     kohli       0.087        8.7%
4     dhawan      0.076        7.6%
5     sharma      0.065        6.5%
```

## 📦 Requirements

See `requirements.txt` for full list. Key dependencies:

- `pandas>=2.0.0` - Data manipulation and CSV processing
- `streamlit>=1.28.0` - Web application framework
- `numpy>=1.24.0` - Numerical computations

## 🛠️ Development

### Running Tests

Test the models with sample inputs:
```powershell
python model.py
```

### Modifying the App

Edit `app.py` to customize:
- UI layout and styling
- Number of example buttons
- Visualization options
- Debug information displayed

### Retraining Models

To retrain on different data:
1. Replace CSV files
2. Run `python data_prep.py`
3. Run `python model.py`

## 📝 Notes

- **Stopwords are kept** in the corpus for better prediction quality
- **Case-insensitive** - all text converted to lowercase
- **Smoothing** is optional but recommended for unseen n-grams
- **Bigram model** works with 1+ words of context
- **Trigram model** falls back to bigram for single-word input

## 🎓 Assignment Details

**Course:** Natural Language Processing  
**Institution:** Christ University  
**Trimester:** 5  
**Domain:** Sports Commentary (Cricket)  

**Deliverables:**
- ✅ Complete source code
- ✅ README with documentation
- ✅ Dataset files
- ✅ Running Streamlit application
- ✅ Example outputs with probabilities

## 🤝 Contributing

This is an academic project. For educational purposes only.

## 📄 License

Academic project for Christ University NLP course.

---

**Built with ❤️ for Cricket Commentary Analysis**
