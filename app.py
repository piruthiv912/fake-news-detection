import streamlit as st
import json
import os
from predictor import NewsPredictor

# Must be the first streamlit command
st.set_page_config(page_title="Fake News Detector", page_icon="🕵️", layout="wide")

# Custom CSS for rich aesthetics and glassmorphism
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1e1e2f 0%, #252542 100%);
        color: #ffffff;
    }
    .main-header {
        font-size: 3rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-family: 'Inter', sans-serif;
    }
    .sub-header {
        text-align: center;
        color: #a0a0b0;
        font-size: 1.2rem;
        margin-bottom: 3rem;
    }
    .glass-panel {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 2rem;
        transition: transform 0.3s ease;
    }
    .glass-panel:hover {
        transform: translateY(-5px);
    }
    .stTextArea textarea {
        background-color: rgba(0,0,0,0.2) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        border-radius: 10px;
    }
    .stButton>button {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
        border: none;
        border-radius: 30px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(78, 205, 196, 0.4);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #4ECDC4;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #a0a0b0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize predictor
@st.cache_resource
def load_predictor():
    return NewsPredictor()

predictor = load_predictor()

def load_metrics():
    try:
        with open('metrics/model_metrics.json', 'r') as f:
            return json.load(f)
    except:
        return None

def main():
    st.markdown('<div class="main-header">Fake News Detection Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Powered by Natural Language Processing and Machine Learning</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### 📝 Input News Content", unsafe_allow_html=True)
        news_title = st.text_input("News Headline (Optional)", placeholder="Enter the headline here...")
        news_text = st.text_area("News Body (Required)", height=250, placeholder="Paste the full article text here...")
        
        analyze_btn = st.button("🔍 Analyze Content")
        st.markdown('</div>', unsafe_allow_html=True)

        if analyze_btn:
            if not news_text:
                st.warning("Please enter some news text to analyze.")
            elif not predictor.ready:
                st.error("Model not found. Please run the training script first.")
            else:
                with st.spinner("Analyzing linguistic patterns..."):
                    combined_input = f"{news_title} {news_text}".strip()
                    prediction, confidence = predictor.predict(combined_input)
                    
                    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
                    st.markdown("### 🎯 Analysis Result", unsafe_allow_html=True)
                    
                    if prediction == "Fake News":
                        st.error(f"🚨 **{prediction}** detected!")
                    else:
                        st.success(f"✅ **{prediction}** detected!")
                        
                    st.progress(float(confidence))
                    st.markdown(f"**Confidence Score:** {confidence*100:.1f}%")
                    st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown("### 📊 Model Performance", unsafe_allow_html=True)
        metrics = load_metrics()
        
        if metrics:
            # Find best model
            model_keys = [k for k in metrics.keys() if k != 'confusion_matrix']
            best_model_name = max(model_keys, key=lambda k: metrics[k]['Accuracy'])
            best_metrics = metrics[best_model_name]
            
            st.markdown(f"**Active Model:** `{best_model_name}`")
            
            st.markdown(f'<div class="metric-label">Accuracy</div><div class="metric-value">{best_metrics["Accuracy"]*100:.1f}%</div>', unsafe_allow_html=True)
            st.markdown("<hr style='border-color: rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
            st.markdown(f'<div class="metric-label">Precision</div><div class="metric-value">{best_metrics["Precision"]*100:.1f}%</div>', unsafe_allow_html=True)
            st.markdown("<hr style='border-color: rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
            st.markdown(f'<div class="metric-label">F1-Score</div><div class="metric-value">{best_metrics["F1_Score"]*100:.1f}%</div>', unsafe_allow_html=True)
            
            if 'confusion_matrix' in best_metrics:
                st.markdown("<br><b>Confusion Matrix</b>", unsafe_allow_html=True)
                cm = best_metrics['confusion_matrix']
                st.markdown(f'''
                <table style="width:100%; text-align:center; background:rgba(0,0,0,0.2); border-radius:10px;">
                    <tr><th></th><th>Pred Fake</th><th>Pred Real</th></tr>
                    <tr><th>Actual Fake</th><td>{cm[0][0]}</td><td>{cm[0][1]}</td></tr>
                    <tr><th>Actual Real</th><td>{cm[1][0]}</td><td>{cm[1][1]}</td></tr>
                </table>
                ''', unsafe_allow_html=True)
        else:
            st.info("Train the model to see performance metrics here.")
            
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == '__main__':
    main()
