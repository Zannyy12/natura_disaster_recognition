import streamlit as st
from ultralytics import YOLO
import pandas as pd
import os
from PIL import Image

# ----------------------------------------------------
# 1. SETUP & PATH CONFIGURATION
# ----------------------------------------------------
st.set_page_config(
    page_title="Natural Disaster Recognition Dashboard",
    page_icon="🌋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom minimal CSS to match a clean developer aesthetic
st.markdown("""
    <style>
        .main { background-color: #f8f9fa; }
        .stTabs [data-baseweb="tab"] { font-size: 1.1rem; font-weight: 600; }
        div[data-testid="stMetricValue"] { font-size: 2rem; color: #1E3A8A; }
    </style>
""", unsafe_allow_html=True)

# Define your paths explicitly
RUN_DIR = "runs\\classify\\disaster_classifier"
MODEL_PATH = os.path.join(RUN_DIR, "weights", "best.pt")

@st.cache_resource
def load_yolo_model(path):
    """Cache the model instance so it doesn't reload on every button click."""
    if os.path.exists(path):
        return YOLO(path)
    return None

model = load_yolo_model(MODEL_PATH)

# ----------------------------------------------------
# 2. SIDEBAR NAVIGATION
# ----------------------------------------------------
st.sidebar.title("🌋 Disaster Classifier")
st.sidebar.markdown("---")

if not os.path.exists(RUN_DIR):
    st.error(f"Could not locate the training run directory at: `{RUN_DIR}`. Please verify your absolute path.")
    st.stop()

# ----------------------------------------------------
# 3. APP HEADER
# ----------------------------------------------------
st.title("📊 Model Analytics & Inference Dashboard")
st.caption(f"Active Experiment Directory: `{RUN_DIR}`")
st.markdown("---")

# Create functional layout tabs
tab_metrics, tab_confusion, tab_inference = st.tabs([
    "Performance Metrics", 
    "Confusion Matrix", 
    "New Image Inference"
])

# ----------------------------------------------------
# TAB 1: MODEL METRICS
# ----------------------------------------------------
with tab_metrics:
    st.header("Training Run Results")
    results_csv_path = os.path.join(RUN_DIR, "results.csv")
    
    if os.path.exists(results_csv_path):
        df = pd.read_csv(results_csv_path)
        # Clean white spaces from column names often present in yolo csv outputs
        df.columns = df.columns.str.strip()
        
        # Grab final epoch data for highlight cards
        final_epoch = df.iloc[-1]
        
        # Build metric layout rows
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Epochs", int(final_epoch.get('epoch', len(df))))
        with col2:
            # YOLO classification tracks top1 and top5 accuracy metrics
            st.metric("Final Top-1 Acc", f"{final_epoch.get('metrics/accuracy_top1', 0):.4f}")
        with col3:
            st.metric("Final Top-5 Acc", f"{final_epoch.get('metrics/accuracy_top5', 0):.4f}")
        with col4:
            st.metric("Final Loss (val)", f"{final_epoch.get('val/loss', 0):.4f}")
            
        st.markdown("### Training Progression Curves")
        results_png_path = os.path.join(RUN_DIR, "results.png")
        if os.path.exists(results_png_path):
            st.image(results_png_path, use_container_width=True, caption="Train/Val Loss & Accuracy over Epochs")
        else:
            st.warning("`results.png` graph not found in directory. Showing metrics table instead.")
            st.dataframe(df)
    else:
        st.warning(f"Could not find `results.csv` at {results_csv_path} to automatically show numeric summaries.")

# ----------------------------------------------------
# TAB 2: CONFUSION MATRIX
# ----------------------------------------------------
with tab_confusion:
    st.header("Classification Analysis")
    st.write(
        "Review your true positive vs false positive distributions. Use the normalized view to see raw percentage performance across your uneven classes."
    )
    
    matrix_col1, matrix_col2 = st.columns(2)
    
    raw_cm_path = os.path.join(RUN_DIR, "confusion_matrix.png")
    norm_cm_path = os.path.join(RUN_DIR, "confusion_matrix_normalized.png")
    
    with matrix_col1:
        st.subheader("Standard Confusion Matrix")
        if os.path.exists(raw_cm_path):
            st.image(raw_cm_path, use_container_width=True)
        else:
            st.error("Standard confusion matrix file missing.")
            
    with matrix_col2:
        st.subheader("Normalized Matrix (%)")
        if os.path.exists(norm_cm_path):
            st.image(norm_cm_path, use_container_width=True)
        else:
            st.error("Normalized confusion matrix file missing.")

# ----------------------------------------------------
# TAB 3: LIVE INFERENCE PIPELINE
# ----------------------------------------------------
with tab_inference:
    st.header("Model Testing Environment")
    
    if model is None:
        st.error(f"Weights file `best.pt` missing at path: `{MODEL_PATH}`. Please check file placement.")
    else:
        uploaded_file = st.file_uploader("Upload an operational image to screen for disaster features...", type=["jpg", "jpeg", "png", "webp"])
        
        if uploaded_file is not None:
            # Process and present image interface layout side-by-side
            inf_col1, inf_col2 = st.columns([1, 1])
            
            image = Image.open(uploaded_file)
            with inf_col1:
                st.subheader("Target Frame")
                st.image(image, use_container_width=True, caption="User input target")
                
            with inf_col2:
                st.subheader("Model Decision & Confidence")
                
                with st.spinner("Executing feedforward inference..."):
                    # Execute prediction pass
                    results = model.predict(source=image, verbose=False)
                    result = results[0]
                    
                    # YOLO classification returns an explicit names dict map and top probs list
                    if hasattr(result, 'probs') and result.probs is not None:
                        probs = result.probs.data.tolist() # Probabilities array
                        names = result.names               # Class label lookups dict
                        
                        # Zip classes with their probabilities and sort descending
                        class_preds = sorted(
                            [{'class': names[i], 'confidence': probs[i]} for i in range(len(probs))],
                            key=lambda x: x['confidence'],
                            reverse=True
                        )
                        
                        # Showcase primary champion class
                        top_pred = class_preds[0]
                        st.success(f"**Identified Class:** `{top_pred['class'].upper()}`")
                        st.metric("Top Classification Confidence", f"{top_pred['confidence']*100:.2f}%")
                        
                        # Build a breakdown table of remaining candidates
                        st.markdown("#### Confidence Spread breakdown:")
                        pred_df = pd.DataFrame(class_preds)
                        pred_df['confidence'] = pred_df['confidence'].apply(lambda x: f"{x*100:.2f}%")
                        st.table(pred_df)
                    else:
                        st.error("The loaded model variant did not generate a classic classification probabilities array.")