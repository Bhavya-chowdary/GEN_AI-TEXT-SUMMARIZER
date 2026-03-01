import streamlit as st
import pdfplumber
from transformers import pipeline
from googletrans import Translator
from evaluation import calculate_rouge
import urllib.parse
import pyperclip
st.set_page_config(layout="wide", page_title="AI PDF Summarizer")
# =========================
# Load Model (Fast + Stable)
# =========================
@st.cache_resource
def load_model():
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6"
    )

summarizer = load_model()
translator = Translator()

# =========================
# Extract Text
# =========================
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

# =========================
# Summarization
# =========================
def summarize_text(text):
    text = text[:1500]
    result = summarizer(
        text,
        max_length=200,
        min_length=80,
        do_sample=False
    )
    return result[0]["summary_text"]

def structured_summary(text):
    intro = summarize_text("Introduction: " + text)
    concepts = summarize_text("Key concepts: " + text)
    conclusion = summarize_text("Conclusion: " + text)

    return f"""
### 📘 Introduction
{intro}

### 📌 Key Concepts
{concepts}

### ✅ Conclusion
{conclusion}
"""

def bullet_summary(text):
    return summarize_text("Give bullet point summary: " + text)

def flow_summary(text):
    return summarize_text("Explain stepwise flow: " + text)

def translate_summary(summary, lang_code):
    if lang_code == "en":
        return summary
    return translator.translate(summary, dest=lang_code).text

# =========================
# UI
# =========================


st.title("🧠 Generative AI PDF Summarizer")

uploaded_files = st.file_uploader(
    "Upload up to 3 PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if "history" not in st.session_state:
    st.session_state.history = []

if uploaded_files:

    col1, col2 = st.columns([3,1])

    with col2:
        st.markdown("## ⚙ Summary Options")

        summary_type = st.selectbox(
            "Select Type",
            [
                "Normal Summary",
                "Structured Summary",
                "Bullet Points",
                "Flow Summary"
            ]
        )

        language_map = {
            "English": "en",
            "Hindi": "hi",
            "Telugu": "te",
            "Tamil": "ta",
            "French": "fr"
        }

        selected_language = st.selectbox(
            "🌍 Select Language",
            list(language_map.keys())
        )

    with col1:
        for index, pdf in enumerate(uploaded_files):

            st.markdown("---")
            st.markdown(f"## 📄 PDF {index+1}: {pdf.name}")

            text = extract_text_from_pdf(pdf)

            with st.spinner("Generating summary..."):

                if summary_type == "Normal Summary":
                    summary = summarize_text(text)
                elif summary_type == "Structured Summary":
                    summary = structured_summary(text)
                elif summary_type == "Bullet Points":
                    summary = bullet_summary(text)
                else:
                    summary = flow_summary(text)

                summary = translate_summary(summary, language_map[selected_language])

            st.text_area("Summary", summary, height=300)

            # Download
            st.download_button(
                "⬇ Download Summary",
                data=summary,
                file_name=f"{pdf.name}_summary.txt"
            )

            # Copy
            if st.button(f"📋 Copy Summary ({pdf.name})"):
                pyperclip.copy(summary)
                st.success("Copied to clipboard!")

            # Share Section
            encoded_text = urllib.parse.quote(summary)
            st.markdown("### 🔗 Share")
            st.markdown(f"[📱 WhatsApp](https://wa.me/?text={encoded_text})")
            st.markdown(f"[📨 Telegram](https://t.me/share/url?url=&text={encoded_text})")
           

            # Evaluation Metrics
            st.markdown("### 📊 ROUGE Scores")
            scores = calculate_rouge(text[:1500], summary)
            st.write(scores)

            st.session_state.history.append({
                "pdf": pdf.name,
                "summary": summary
            })


# Sidebar History
st.sidebar.title("🕒 History")

for item in st.session_state.history:
    st.sidebar.markdown(f"**📄 {item['pdf']}**")
    st.sidebar.write(item['summary'][:100] + "...")