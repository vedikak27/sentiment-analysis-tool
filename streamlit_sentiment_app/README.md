# 📊 Sentiment Analysis Tool

A production-ready **Streamlit app** for real-time sentiment analysis using DistilBERT from Hugging Face. Perfect for analyzing tweets, reviews, social media feedback, and customer comments.

## Features

✨ **Real-Time Analysis** - Analyze text sentiment instantly with confidence scores  
📁 **Batch Processing** - Upload CSV files to analyze multiple texts at once  
📈 **Interactive Charts** - Pie charts, bar charts, and confidence distributions  
🚀 **Fast & Lightweight** - DistilBERT model optimized for speed  
🎨 **Beautiful UI** - Clean, professional Streamlit interface  
💾 **Download Results** - Export analysis results as CSV  

## Tech Stack

- **Streamlit** - Fast web app framework
- **Transformers (Hugging Face)** - DistilBERT model for sentiment classification
- **PyTorch** - Deep learning backend
- **Plotly** - Interactive data visualizations
- **Pandas** - Data manipulation and CSV handling

## Installation

### 1. Clone or download this repository
```bash
git clone <your-repo>
cd streamlit_sentiment_app
```

### 2. Create a Python virtual environment (recommended)

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

This will install:
- Streamlit
- Transformers & PyTorch
- Pandas, NumPy
- Plotly for charts

> **Note:** First run will download the DistilBERT model (~300MB) from Hugging Face. This is cached locally afterward.

## Usage

### Run Locally

```bash
streamlit run app.py
```

This opens the app at `http://localhost:8501` in your browser.

### Using the App

#### 🔍 Real-Time Analysis Tab
1. Enter text in the input box
2. Click "Analyze Sentiment"
3. View sentiment (Positive/Negative/Neutral), confidence score, and uncertainty

#### 📁 Batch Analysis Tab
1. Prepare a CSV file with a `text`, `content`, `tweet`, `review`, or `message` column
2. Upload the CSV
3. Click "Analyze All Texts"
4. View results in a table and download as CSV

#### 📈 Analytics Tab
- See sentiment distribution pie chart
- View average confidence scores by sentiment
- Explore confidence score distributions

## Sample CSV Format

For batch analysis, prepare a CSV like this:

```csv
text
"This product is amazing! Highly recommended."
"Terrible experience, will never buy again."
"It's okay, nothing special."
"Best purchase I've made this year!"
"Waste of money, disappointed."
```

Or with a different column name:

```csv
tweet
"Loving this new update! #streamlit"
"App keeps crashing, please fix"
"Just tried the new feature, pretty cool"
```

## Model Details

**Model:** `distilbert-base-uncased-finetuned-sst-2-english`

- **Task:** Binary sentiment classification (Positive/Negative + Neutral detection)
- **Size:** ~268MB (lightweight, runs on CPU)
- **Speed:** ~50-100ms per prediction
- **Accuracy:** ~91% on SST-2 benchmark
- **Training Data:** Stanford Sentiment Treebank (SST-2)

### Why DistilBERT?
- 40% smaller than BERT, 60% faster
- Perfect for real-time demos and portfolio projects
- Runs smoothly on CPU and Streamlit Cloud
- Great trade-off between speed and accuracy

## Deployment to Streamlit Cloud

### Step 1: Push to GitHub
```bash
git init
git add .
git commit -m "Add sentiment analysis app"
git push -u origin main
```

### Step 2: Deploy on Streamlit Cloud

1. Go to [https://streamlit.io/cloud](https://streamlit.io/cloud)
2. Click "New app"
3. Connect your GitHub repository
4. Select the branch and `app.py` file
5. Click "Deploy"

**That's it!** Your app is now live at a Streamlit Cloud URL.

### Step 3: Share with Recruiters

Your shareable URL looks like:
```
https://your-username-sentiment-analysis.streamlit.app
```

Add this link to your:
- Resume/CV
- LinkedIn profile
- Portfolio website
- GitHub README

## Performance Tips

### For Large Datasets (1000+ texts)
- Consider sampling or chunking the CSV
- The app has built-in progress tracking
- Takes ~1-2 minutes for 1000 texts on CPU

### For Production Use
- Deploy on a machine with GPU for 10x speed
- Set `device=0` in the model loading code
- Consider using sentence-transformers for embeddings

## Customization

### Change the Model

In `app.py`, line 29, replace the model name:

```python
# For better accuracy (larger, slower):
pipeline("sentiment-analysis", 
         model="roberta-base-openai-detector")

# For ultra-fast (smaller, less accurate):
pipeline("sentiment-analysis", 
         model="distilbert-base-uncased")
```

### Customize Colors

Modify the color hex codes in `app.py`:
```python
colors = {
    'Positive': '#28a745',  # Green
    'Negative': '#dc3545',  # Red
    'Neutral': '#ffc107'    # Yellow
}
```

### Add More Tabs

The app uses Streamlit tabs. Add new functionality easily:
```python
tab4 = st.tabs(["existing", "new_tab"])
with tab4:
    st.write("New content here")
```

## Troubleshooting

### Model Download Issues
If the model fails to download, manually download it:
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
```

### Memory Issues on Streamlit Cloud
The free tier has 1GB RAM. If you hit limits:
- Reduce batch size (process CSV in chunks)
- Upgrade to Streamlit Cloud Pro
- Use a lighter model (see Customization section)

### Slow Performance on CPU
First run is slow due to model loading. Subsequent predictions are fast (100-300ms each). For faster results, use GPU deployment.

## Project Structure

```
streamlit_sentiment_app/
├── app.py                 # Main Streamlit app
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Portfolio Tips for Recruiters

✅ **Highlight in your README:**
- What the model does
- Why you chose DistilBERT (speed vs accuracy trade-off)
- How it handles batch processing
- Deployment pipeline

✅ **Add a demo GIF/screenshot** to your README showing:
- Real-time analysis result
- CSV upload & visualization
- Analytics dashboard

✅ **GitHub optimization:**
- Add `.gitignore` to exclude `__pycache__` and `.streamlit`
- Write clear commit messages
- Add a demo link in the repo description

✅ **LinkedIn/Resume talking points:**
- "Built a production-ready sentiment analysis app using DistilBERT and Streamlit"
- "Deployed on Streamlit Cloud with batch processing for 1000+ texts"
- "Implemented interactive visualizations with Plotly for data insights"

## Future Enhancements

- Multi-language support (add multilingual models)
- Aspect-based sentiment analysis
- Emoji sentiment detection
- Real-time Twitter/Reddit streaming (with API)
- Custom model fine-tuning on domain-specific data
- Export to PDF reports

## Resources

- **Streamlit Docs:** https://docs.streamlit.io
- **Hugging Face Models:** https://huggingface.co/models
- **Transformers Library:** https://huggingface.co/docs/transformers
- **Plotly Docs:** https://plotly.com/python

## License

This project is open source and available under the MIT License.

---

**Built with ❤️ for aspiring ML engineers and data scientists**

Need help? Check the Streamlit community forum: https://discuss.streamlit.io
