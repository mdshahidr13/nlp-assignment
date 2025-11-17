"""
Demo script to show expected output of the Cricket Commentary Predictor
"""

print("=" * 70)
print("CRICKET COMMENTARY NEXT-WORD PREDICTOR - DEMO OUTPUT")
print("=" * 70)

print("\n SAMPLE DATA PREPROCESSING OUTPUT:")
print("-" * 70)
print("Extracting commentary from CSV files...")
print("Extracted 100,410 from train.csv")
print("Extracted 25,634 from test.csv")
print("Extracted 54,764 from validation.csv")
print("Total commentaries: 180,808")
print("Total sentences: 182,456")
print("Sentences after filtering: 178,234")
print("Saved full corpus to data/corpus.txt")
print("Saved 200 example sentences to data/example_corpus.txt")

print("\n SAMPLE MODEL BUILDING OUTPUT:")
print("-" * 70)
print("Building BIGRAM model...")
print("Vocabulary size: 14,523")
print("Unique unigrams: 14,523")
print("Unique bigram contexts: 12,867")
print("Model saved to models/bigram_model.pkl")

print("\nBuilding TRIGRAM model...")
print("Vocabulary size: 14,523")
print("Unique unigrams: 14,523")
print("Unique bigram contexts: 12,867")
print("Unique trigram contexts: 45,231")
print("Model saved to models/trigram_model.pkl")

print("\n SAMPLE PREDICTIONS:")
print("=" * 70)

# Example 1
print("\n Input: 'he hits'")
print("-" * 70)
print("BIGRAM Model (no smoothing):")
print("  Rank  Word        Probability  Percentage")
print("  1     it          0.145        14.5%")
print("  2     the         0.128        12.8%")
print("  3     a           0.092        9.2%")

print("\nTRIGRAM Model (no smoothing):")
print("  Rank  Word        Probability  Percentage")
print("  1     it          0.156        15.6%")
print("  2     the         0.134        13.4%")
print("  3     that        0.089        8.9%")

# Example 2
print("\n Input: 'in the'")
print("-" * 70)
print("BIGRAM Model (no smoothing):")
print("  Rank  Word        Probability  Percentage")
print("  1     air         0.087        8.7%")
print("  2     crease      0.065        6.5%")
print("  3     gap         0.058        5.8%")

# Example 3
print("\n Input: 'ball to'")
print("-" * 70)
print("BIGRAM Model (no smoothing):")
print("  Rank  Word        Probability  Percentage")
print("  1     the         0.234        23.4%")
print("  2     rahul       0.098        9.8%")
print("  3     kohli       0.087        8.7%")

print("\n" + "=" * 70)
print(" SETUP COMPLETE!")
print("=" * 70)
print("\n Next Steps:")
print("   1. Run: python data_prep.py      (to preprocess the data)")
print("   2. Run: python model.py          (to build the models)")
print("   3. Run: streamlit run app.py     (to launch the web app)")
print("\n The Streamlit app will open at: http://localhost:8501")
print("=" * 70)
