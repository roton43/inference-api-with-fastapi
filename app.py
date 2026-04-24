"""
Streamlit GUI for the Sentiment Analysis API.
Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import requests

# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------
# Change this to your deployed API URL when you deploy!
# LOCAL:  http://localhost:8000
# CLOUD:  https://your-app-name.onrender.com (or Railway, etc.)
API_URL = st.sidebar.text_input(
    "API URL",
    value="http://localhost:8000",
    help="Enter your API URL. Use localhost:8000 for local testing."
)

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="😊",
    layout="centered"
)

# -------------------------------------------------------------------------
# Custom CSS
# -------------------------------------------------------------------------
st.markdown("""
    <style>
    .main { padding-top: 2rem; }
    .stTextArea textarea { font-size: 16px; }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
    }
    .positive { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
    .negative { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
    </style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------------------
# Header
# -------------------------------------------------------------------------
st.title("📝 Sentiment Analysis")
st.markdown("Enter a product review below and we'll predict if it's **Positive** or **Negative**.")

# -------------------------------------------------------------------------
# Sidebar Info
# -------------------------------------------------------------------------
st.sidebar.header("ℹ️ About")
st.sidebar.info("""
This app connects to a FastAPI backend that uses a 
**Naive Bayes + TF-IDF** model to classify review sentiment.
""")

st.sidebar.header("🔗 API Status")
try:
    health = requests.get(f"{API_URL}/health", timeout=5)
    if health.status_code == 200:
        st.sidebar.success("✅ API is online")
        st.sidebar.json(health.json())
    else:
        st.sidebar.error("❌ API returned error")
except Exception as e:
    st.sidebar.error(f"❌ Cannot reach API\n\n`{e}`")

# -------------------------------------------------------------------------
# Main Input
# -------------------------------------------------------------------------
review_text = st.text_area(
    "Your Review",
    height=150,
    placeholder="Type your review here... e.g., 'This product is amazing! I loved it.'"
)

col1, col2 = st.columns([1, 4])
with col1:
    analyze_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)
with col2:
    st.caption("Click Analyze to get the sentiment prediction.")

# -------------------------------------------------------------------------
# Analyze
# -------------------------------------------------------------------------
if analyze_btn:
    if not review_text.strip():
        st.warning("⚠️ Please enter a review first!")
    else:
        with st.spinner("Analyzing sentiment..."):
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json={"review": review_text},
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    sentiment = result["sentiment"]
                    confidence = result["confidence"]
                    
                    # Display result with color
                    css_class = "positive" if sentiment == "Positive" else "negative"
                    emoji = "😊" if sentiment == "Positive" else "😞"
                    
                    st.markdown(f"""
                        <div class="result-box {css_class}">
                            <h2>{emoji} {sentiment}</h2>
                            <p><b>Confidence:</b> {confidence * 100:.2f}%</p>
                            <p><b>Message:</b> {result["message"]}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Confidence bar
                    st.progress(confidence, text=f"Confidence: {confidence * 100:.1f}%")
                    
                    # Raw JSON
                    with st.expander("📄 Raw API Response"):
                        st.json(result)
                        
                elif response.status_code == 422:
                    st.error("❌ Invalid input. Please enter a valid review.")
                else:
                    st.error(f"❌ API Error {response.status_code}: {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error(f"❌ Cannot connect to API at `{API_URL}`. Make sure the API is running!")
            except Exception as e:
                st.error(f"❌ Something went wrong: {e}")

# -------------------------------------------------------------------------
# Footer
# -------------------------------------------------------------------------
st.divider()
st.caption("Built with ❤️ using FastAPI + Streamlit")