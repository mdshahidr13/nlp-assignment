"""
Quick Setup and Run Script
This script will guide you through setting up and running the Cricket Commentary Predictor
"""

import os
import sys

print("=" * 70)
print("🏏 CRICKET COMMENTARY NEXT-WORD PREDICTOR - SETUP GUIDE")
print("=" * 70)

# Check if required CSV files exist
print("\n1️⃣ Checking dataset files...")
files_to_check = ['train.csv', 'test.csv', 'validation.csv']
all_files_present = True

for file in files_to_check:
    if os.path.exists(file):
        print(f"   ✅ {file} found")
    else:
        print(f"   ❌ {file} NOT found")
        all_files_present = False

if not all_files_present:
    print("\n⚠️  ERROR: Missing dataset files!")
    print("   Please ensure train.csv, test.csv, and validation.csv are in the project directory.")
    sys.exit(1)

print("\n2️⃣ Checking Python packages...")
try:
    import pandas
    print("   ✅ pandas installed")
except ImportError:
    print("   ❌ pandas NOT installed - Run: pip install pandas")

try:
    import streamlit
    print("   ✅ streamlit installed")
except ImportError:
    print("   ❌ streamlit NOT installed - Run: pip install streamlit")

try:
    import numpy
    print("   ✅ numpy installed")
except ImportError:
    print("   ❌ numpy NOT installed - Run: pip install numpy")

print("\n3️⃣ Setup Steps:")
print("-" * 70)
print("   Step 1: Install packages (if needed)")
print("           pip install -r requirements.txt")
print()
print("   Step 2: Preprocess the data")
print("           python data_prep.py")
print("           This will create data/corpus.txt and data/example_corpus.txt")
print()
print("   Step 3: Build the models")
print("           python model.py")
print("           This will create models/bigram_model.pkl and models/trigram_model.pkl")
print()
print("   Step 4: Launch the Streamlit app")
print("           streamlit run app.py")
print("           The app will open at http://localhost:8501")
print()

# Check if data has been preprocessed
if os.path.exists('data/corpus.txt'):
    print("   ✅ Data preprocessing completed")
else:
    print("   ⏳ Data preprocessing pending - Run: python data_prep.py")

# Check if models have been built
if os.path.exists('models/bigram_model.pkl') and os.path.exists('models/trigram_model.pkl'):
    print("   ✅ Models built")
else:
    print("   ⏳ Model building pending - Run: python model.py")

print("\n" + "=" * 70)
print("📚 PROJECT STRUCTURE:")
print("=" * 70)
print("""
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
├── demo.py                     # Demo output script
├── setup_guide.py              # This file
│
├── requirements.txt            # Python dependencies
└── README.md                   # Documentation
""")

print("=" * 70)
print("🚀 READY TO START!")
print("=" * 70)
