"""
Streamlit App for Cricket Commentary Next-Word Predictor
Interactive UI for n-gram language model predictions.
"""

import streamlit as st
import os
import sys
from model import NGramModel
import pandas as pd


# Page configuration
st.set_page_config(
    page_title="Cricket Commentary Predictor",
    page_icon="🏏",
    layout="wide"
)

# Title and description
st.title(" Cricket Commentary Next-Word Predictor")
st.markdown("""
This app predicts the next word in cricket commentary using **n-gram language models**.
Enter 1-3 words and get suggestions based on real cricket commentary data!
""")

# Sidebar controls
st.sidebar.header("Model Settings")

# Model selection
model_type = st.sidebar.radio(
    "Select Model:",
    options=["bigram", "trigram"],
    index=0
)

# Smoothing toggle
use_smoothing = st.sidebar.checkbox(
    "Enable Laplace Smoothing",
    value=False,
    help="Add-one smoothing to handle unseen n-grams"
)

# Number of suggestions
top_k = st.sidebar.slider(
    "Number of Suggestions:",
    min_value=3,
    max_value=10,
    value=5,
    step=1
)

# Show debug info
show_debug = st.sidebar.checkbox(
    "Show Debugging Info",
    value=True,
    help="Display n-gram counts and sample sentences"
)


@st.cache_resource
def load_model(model_type: str, smoothing: bool):
    """Load the n-gram model with caching."""
    model_path = f"models/{model_type}_model.pkl"
    
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}")
        st.info("Please run `python model.py` to build the models first.")
        return None
    
    model = NGramModel.load(model_path)
    model.smoothing = smoothing  # Update smoothing setting
    return model


@st.cache_data
def load_corpus():
    """Load corpus sentences for debugging."""
    corpus_path = "data/corpus.txt"
    if os.path.exists(corpus_path):
        with open(corpus_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    return []


def find_sample_sentences(corpus: list, ngram: str, max_samples: int = 5):
    """Find sample sentences containing the n-gram."""
    ngram_lower = ngram.lower()
    samples = []
    
    for sentence in corpus:
        if ngram_lower in sentence.lower():
            samples.append(sentence)
            if len(samples) >= max_samples:
                break
    
    return samples


# Main app
def main():
    # Load model
    model = load_model(model_type, use_smoothing)
    
    if model is None:
        st.stop()
    
    # Load corpus for debugging
    corpus = load_corpus() if show_debug else []
    
    # Input section
    st.header(" Enter Your Text")
    
    # Example buttons
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("Try: 'he hits'"):
            st.session_state.user_input = "he hits"
    with col2:
        if st.button("Try: 'in the'"):
            st.session_state.user_input = "in the"
    with col3:
        if st.button("Try: 'ball to'"):
            st.session_state.user_input = "ball to"
    with col4:
        if st.button("Try: 'the bowler'"):
            st.session_state.user_input = "the bowler"
    
    # Text input
    user_input = st.text_input(
        "Type 1-3 words:",
        value=st.session_state.get('user_input', ''),
        placeholder="e.g., 'he hits', 'in the', 'ball to'",
        key='input_field'
    )
    
    if user_input:
        # Clean input
        user_input = user_input.strip().lower()
        tokens = user_input.split()
        
        # Validate input
        if len(tokens) == 0:
            st.warning("Please enter at least one word.")
            return
        
        if len(tokens) > 3:
            st.warning("Please enter at most 3 words.")
            return
        
        # Display input info
        st.info(f"**Input:** `{user_input}` | **Model:** {model_type.upper()} | **Smoothing:** {'ON' if use_smoothing else 'OFF'}")
        
        # Get predictions
        suggestions = model.suggest_next(user_input, top_k=top_k)
        
        # Display results
        st.header("Predictions")
        
        if not suggestions:
            st.warning("No predictions found. Try enabling smoothing or use different words.")
        else:
            # Create results table
            results_data = []
            for rank, (word, prob) in enumerate(suggestions, 1):
                results_data.append({
                    "Rank": rank,
                    "Word": word,
                    "Probability": f"{prob:.3f}",
                    "Percentage": f"{prob*100:.1f}%"
                })
            
            results_df = pd.DataFrame(results_data)
            
            # Display as formatted table
            st.dataframe(
                results_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", width="small"),
                    "Word": st.column_config.TextColumn("Word", width="medium"),
                    "Probability": st.column_config.TextColumn("Probability", width="medium"),
                    "Percentage": st.column_config.TextColumn("Percentage", width="medium")
                }
            )
            
            # Bar chart visualization
            st.subheader("Probability Distribution")
            chart_data = pd.DataFrame({
                'Word': [item[0] for item in suggestions],
                'Probability': [item[1] for item in suggestions]
            })
            st.bar_chart(chart_data.set_index('Word'))
        
        # Debugging section
        if show_debug:
            st.header("Debugging Information")
            
            # N-gram counts
            st.subheader("N-gram Counts")
            counts_df = model.get_ngram_counts_view(user_input, top_k=10)
            
            if not counts_df.empty:
                st.dataframe(counts_df, hide_index=True, use_container_width=True)
            else:
                st.info("No n-gram counts found for this context.")
            
            # Sample sentences
            if corpus and suggestions:
                st.subheader("Sample Sentences")
                
                # Show samples for top prediction
                top_word = suggestions[0][0]
                if model_type == "bigram":
                    search_ngram = f"{tokens[-1]} {top_word}"
                else:
                    if len(tokens) >= 2:
                        search_ngram = f"{tokens[-2]} {tokens[-1]} {top_word}"
                    else:
                        search_ngram = f"{tokens[-1]} {top_word}"
                
                samples = find_sample_sentences(corpus, search_ngram, max_samples=5)
                
                if samples:
                    st.markdown(f"**Examples containing:** `{search_ngram}`")
                    for i, sample in enumerate(samples, 1):
                        # Highlight the n-gram in the sentence
                        highlighted = sample.replace(
                            search_ngram, 
                            f"**{search_ngram}**"
                        )
                        st.markdown(f"{i}. {highlighted}")
                else:
                    st.info(f"No sample sentences found containing '{search_ngram}'")
    
    # Footer with model stats
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Statistics")
    st.sidebar.write(f"**Vocabulary Size:** {model.vocab_size:,}")
    st.sidebar.write(f"**Unique Words:** {len(model.unigram_counts):,}")
    st.sidebar.write(f"**Bigram Contexts:** {len(model.bigram_counts):,}")
    if model.n >= 3:
        st.sidebar.write(f"**Trigram Contexts:** {len(model.trigram_counts):,}")
    
    # About section
    with st.sidebar.expander("``About"):
        st.markdown("""
        **Cricket Commentary Predictor**
        
        This application uses n-gram language models trained on real cricket 
        commentary data to predict the next word.
        
        **Models:**
        - **Bigram:** P(w₂ | w₁)
        - **Trigram:** P(w₃ | w₁, w₂)
        
        **Smoothing:**
        - Laplace (add-one) smoothing handles unseen n-grams
        
        **Dataset:** Cricket Commentary Dataset (train + test + validation)
        """)


if __name__ == "__main__":
    main()
