# Endiro Coffee NLP Classifier
# Author: Oboire Edison
# To run: open terminal and execute
#        python -m streamlit run Streamlit_Endiro_Classifier.py

import os, re, string, joblib, spacy, streamlit as st

# ===== CONFIG =====
MODEL_PATH = os.path.join(os.path.dirname(__file__), "Oboire_model.joblib")

DOMAIN_STOPWORDS = {
    "endiro","coffee","uganda","kampala","menu","home","page","click","back",
    "sign","cart","order","delivery","account","shop","visit","aurora","illinois"
}

STYLE = {
    "menu_food": ("Menu / Food Content","#1b5e20","#e8f5e9"),
    "brand_mission": ("Brand Mission and Identity","#bf360c","#fbe9e7"),
    "social_training": ("Social Impact and Training","#1a237e","#e8eaf6"),
    "location_info": ("Location Information","#880e4f","#fce4ec"),
    "wholesale_product": ("Wholesale / Product","#e65100","#fff3e0"),
}

SAMPLES = {
    "Menu":"Try our Bukalasi espresso with croissant and groundnut sauce.",
    "Mission":"Committed to ending child vulnerability via tree-to-cup coffee.",
    "Academy":"Offers barista training for people with neurodevelopmental disabilities.",
    "Location":"Find us on Bombo Road near Gulu Highway, Nakasero.",
    "Wholesale":"Order Uganda Bududa Bukalasi green coffee, 1kg wholesale."
}

# ===== LOADERS =====
@st.cache_resource
def load_nlp():
    nlp = spacy.load("en_core_web_sm")
    for w in DOMAIN_STOPWORDS:
        nlp.vocab[w].is_stop = True
    return nlp

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found: {MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)

# ===== PREPROCESS =====
def preprocess(text, nlp):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+|\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join([t.lemma_ for t in nlp(text)
                     if t.is_alpha and not t.is_stop and len(t) >= 3])

# ===== APP =====
st.set_page_config("Endiro Coffee Classifier", layout="wide")
st.title("Endiro Coffee Content Classifier")
st.write("SmartScrapers Uganda | Oboire Edison")
st.markdown("---")

bundle = load_model()
nlp = load_nlp()
vectorizer = bundle["vectorizer"]
clf = bundle["classifier"]

col_main, col_side = st.columns([2, 1])

with col_main:
    st.subheader("Enter text to classify")

    # Sample buttons
    btn_cols = st.columns(len(SAMPLES))
    for i, (k, v) in enumerate(SAMPLES.items()):
        if btn_cols[i].button(k):
            st.session_state["input_text"] = v

    user_input = st.text_area(
        "",
        value=st.session_state.get("input_text", ""),
        height=150,
        placeholder="Type or paste text here..."
    )

    if st.button("Classify"):
        if not user_input.strip():
            st.warning("Enter some text first.")
        else:
            tokens = preprocess(user_input, nlp)
            if len(tokens.split()) < 3:
                st.warning("Not enough meaningful words (min 3 tokens).")
            else:
                pred = clf.predict(vectorizer.transform([tokens]))[0]
                label = STYLE.get(pred, (pred, "#333", "#f5f5f5"))[0]
                st.success(f"Predicted Category: {label}")
                st.caption(f"Preprocessed tokens: {tokens[:230]}{'...' if len(tokens) > 230 else ''}")

with col_side:
    st.subheader("How it works")
    st.info("1. Type text or use a sample\n2. Click Classify\n3. View predicted category")
    st.subheader("Categories")
    for _, (label, _, _) in STYLE.items():
        st.markdown(f"- {label}")
    st.subheader("Model Info")
    st.markdown(
        f"- Classifier: {bundle.get('model_name','Linear SVM')}\n"
        f"- Vectorizer: TF-IDF\n- NLP: spaCy en_core_web_sm"
    )

st.markdown("---")
st.caption("Built with Streamlit, spaCy, scikit-learn | Oboire Edison")