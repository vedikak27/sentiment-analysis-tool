import streamlit as st
import pandas as pd
import numpy as np
from transformers import pipeline
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO
import time

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .sentiment-positive {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #28a745;
    }
    .sentiment-negative {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #dc3545;
    }
    .sentiment-neutral {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
@st.cache_resource
def load_model():
    """Load the DistilBERT model (cached for performance)"""
    return pipeline("sentiment-analysis", 
                   model="distilbert-base-uncased-finetuned-sst-2-english",
                   device=-1)  # Use CPU; change to 0 for GPU

# Load model
sentiment_analyzer = load_model()

def analyze_sentiment(text):
    """Analyze sentiment of input text"""
    if not text.strip():
        return None
    
    result = sentiment_analyzer(text[:512])[0]  # Limit to 512 tokens for performance
    
    # Map model output to readable labels
    label = result['label']
    score = result['score']
    
    if label == 'POSITIVE':
        sentiment = 'Positive'
    elif label == 'NEGATIVE':
        sentiment = 'Negative'
    else:
        sentiment = 'Neutral'
    
    return {
        'sentiment': sentiment,
        'confidence': score,
        'text': text
    }

def analyze_batch(texts):
    """Analyze sentiment for multiple texts"""
    results = []
    progress_bar = st.progress(0)
    
    for idx, text in enumerate(texts):
        result = analyze_sentiment(text)
        if result:
            results.append(result)
        progress_bar.progress((idx + 1) / len(texts))
    
    return results

def create_sentiment_distribution_chart(results_df):
    """Create sentiment distribution pie chart"""
    sentiment_counts = results_df['sentiment'].value_counts()
    
    colors = {'Positive': '#28a745', 'Negative': '#dc3545', 'Neutral': '#ffc107'}
    color_list = [colors.get(s, '#888888') for s in sentiment_counts.index]
    
    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title="Sentiment Distribution",
        color_discrete_map=colors,
        hole=0.3
    )
    
    fig.update_traces(
        textposition='inside',
        textinfo='percent+label'
    )
    
    return fig

def create_confidence_chart(results_df):
    """Create average confidence by sentiment"""
    confidence_by_sentiment = results_df.groupby('sentiment')['confidence'].mean().sort_values(ascending=False)
    
    fig = go.Figure(data=[
        go.Bar(
            x=confidence_by_sentiment.index,
            y=confidence_by_sentiment.values,
            marker=dict(
                color=['#28a745', '#ffc107', '#dc3545'],
            ),
            text=confidence_by_sentiment.values.round(3),
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title="Average Confidence Score by Sentiment",
        xaxis_title="Sentiment",
        yaxis_title="Confidence Score",
        yaxis=dict(range=[0, 1]),
        hovermode='x unified'
    )
    
    return fig

# Main app
st.title("📊 Sentiment Analysis Tool")
st.markdown("Analyze sentiment in real-time using DistilBERT. Perfect for social media, reviews, and feedback!")

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    **Model:** DistilBERT (finetuned on SST-2)
    
    **Features:**
    - Real-time text analysis
    - Batch CSV processing
    - Confidence scores
    - Visual sentiment distribution
    
    **Use Cases:**
    - Social media sentiment
    - Product review analysis
    - Customer feedback
    - Brand monitoring
    """)

# Tab structure
tab1, tab2, tab3 = st.tabs(["🔍 Real-Time Analysis", "📁 Batch Analysis", "📈 Analytics"])

# ===== TAB 1: Real-Time Analysis =====
with tab1:
    st.header("Real-Time Sentiment Analysis")
    
    # Text input
    user_input = st.text_area(
        "Enter text to analyze:",
        placeholder="Type a sentence, tweet, or review...",
        height=150,
        key="real_time_input"
    )
    
    if st.button("🔍 Analyze Sentiment", key="analyze_btn"):
        if user_input.strip():
            with st.spinner("Analyzing sentiment..."):
                result = analyze_sentiment(user_input)
            
            if result:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    sentiment_color = {
                        'Positive': '🟢',
                        'Negative': '🔴',
                        'Neutral': '🟡'
                    }
                    st.metric(
                        "Sentiment",
                        f"{sentiment_color.get(result['sentiment'], '⚪')} {result['sentiment']}"
                    )
                
                with col2:
                    st.metric(
                        "Confidence",
                        f"{result['confidence']:.2%}"
                    )
                
                with col3:
                    opposite_sentiment = {
                        'Positive': 1 - result['confidence'],
                        'Negative': 1 - result['confidence'],
                        'Neutral': 1 - result['confidence']
                    }
                    st.metric(
                        "Uncertainty",
                        f"{opposite_sentiment.get(result['sentiment'], 0):.2%}"
                    )
                
                # Visual indicator
                sentiment_emoji = {
                    'Positive': '😊 Positive',
                    'Negative': '😞 Negative',
                    'Neutral': '😐 Neutral'
                }
                
                st.markdown(f"""
                <div class="sentiment-{result['sentiment'].lower()}">
                <h4>{sentiment_emoji.get(result['sentiment'], 'Unknown')}</h4>
                <p><strong>Confidence:</strong> {result['confidence']:.2%}</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Please enter some text to analyze.")

# ===== TAB 2: Batch Analysis =====
with tab2:
    st.header("Batch Analysis - Upload CSV")
    
    uploaded_file = st.file_uploader(
        "Upload a CSV file with text data",
        type="csv",
        help="CSV should have a 'text' or 'content' column"
    )
    
    if uploaded_file is not None:
        # Read CSV
        df = pd.read_csv(uploaded_file)
        
        st.write(f"📊 Loaded {len(df)} rows")
        st.dataframe(df.head(), use_container_width=True)
        
        # Find text column
        text_columns = [col for col in df.columns if col.lower() in ['text', 'content', 'tweet', 'review', 'message']]
        
        if text_columns:
            text_col = st.selectbox("Select text column:", text_columns)
        else:
            text_col = st.selectbox("Select text column:", df.columns)
        
        if st.button("🚀 Analyze All Texts", key="batch_analyze_btn"):
            texts = df[text_col].astype(str).tolist()
            
            with st.spinner(f"Analyzing {len(texts)} texts..."):
                results = analyze_batch(texts)
            
            # Create results dataframe
            results_df = pd.DataFrame(results)
            
            # Display results
            st.success(f"✅ Analyzed {len(results_df)} texts successfully!")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                positive_count = (results_df['sentiment'] == 'Positive').sum()
                st.metric("Positive", positive_count, f"{positive_count/len(results_df)*100:.1f}%")
            
            with col2:
                negative_count = (results_df['sentiment'] == 'Negative').sum()
                st.metric("Negative", negative_count, f"{negative_count/len(results_df)*100:.1f}%")
            
            with col3:
                neutral_count = (results_df['sentiment'] == 'Neutral').sum()
                st.metric("Neutral", neutral_count, f"{neutral_count/len(results_df)*100:.1f}%")
            
            # Display detailed results
            st.subheader("Detailed Results")
            
            # Add a sortable/filterable results table
            filter_sentiment = st.multiselect(
                "Filter by sentiment:",
                options=['Positive', 'Negative', 'Neutral'],
                default=['Positive', 'Negative', 'Neutral']
            )
            
            filtered_df = results_df[results_df['sentiment'].isin(filter_sentiment)].copy()
            filtered_df['confidence'] = filtered_df['confidence'].apply(lambda x: f"{x:.2%}")
            filtered_df['text'] = filtered_df['text'].apply(lambda x: x[:100] + "..." if len(x) > 100 else x)
            
            st.dataframe(filtered_df, use_container_width=True, hide_index=True)
            
            # Download results
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv"
            )
            
            # Store for analytics tab
            st.session_state.batch_results = results_df

# ===== TAB 3: Analytics =====
with tab3:
    st.header("📈 Analytics & Insights")
    
    if 'batch_results' in st.session_state and len(st.session_state.batch_results) > 0:
        results_df = st.session_state.batch_results
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(create_sentiment_distribution_chart(results_df), use_container_width=True)
        
        with col2:
            st.plotly_chart(create_confidence_chart(results_df), use_container_width=True)
        
        # Additional insights
        st.subheader("📊 Key Insights")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            avg_confidence = results_df['confidence'].mean()
            st.metric("Overall Confidence", f"{avg_confidence:.2%}")
        
        with col2:
            most_common = results_df['sentiment'].value_counts().idxmax()
            st.metric("Most Common Sentiment", most_common)
        
        with col3:
            most_confident = results_df[results_df['confidence'] == results_df['confidence'].max()]['sentiment'].iloc[0]
            st.metric("Highest Confidence Sentiment", most_confident)
        
        # Confidence distribution
        st.subheader("Confidence Score Distribution")
        
        fig = go.Figure()
        
        for sentiment in ['Positive', 'Negative', 'Neutral']:
            sentiment_data = results_df[results_df['sentiment'] == sentiment]['confidence']
            if len(sentiment_data) > 0:
                fig.add_trace(go.Histogram(
                    x=sentiment_data,
                    name=sentiment,
                    opacity=0.7
                ))
        
        fig.update_layout(
            barmode='overlay',
            title="Confidence Score Distribution by Sentiment",
            xaxis_title="Confidence Score",
            yaxis_title="Frequency",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info("👈 Upload and analyze a CSV file to see analytics here!")

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888;'>
    <p>Built with Streamlit 🎈 | Powered by Hugging Face 🤗</p>
    <p><small>Model: distilbert-base-uncased-finetuned-sst-2-english</small></p>
</div>
""", unsafe_allow_html=True)
