import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

@st.cache_resource
def train_model():
    sp = pd.read_csv('spam.csv')
    
    x = sp['Message'].values
    y = sp['Category'].values
    
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    
    cv = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    x_train_cv = cv.fit_transform(x_train)
    x_test_cv = cv.transform(x_test)
    
    model = SVC(random_state=42, class_weight='balanced')
    model.fit(x_train_cv, y_train)
    
    return sp, model, cv, x_test_cv, y_test

# Load the data and trained model
sp, model, cv, x_test_cv, y_test = train_model()

# Function to save feedback and retrain model
def save_feedback(message, category):
    # Read just the top of the CSV to get the exact column order
    df_template = pd.read_csv('spam.csv', nrows=0) 
    # Quote the message to handle commas properly
    new_data = pd.DataFrame({'Category': [category], 'Message': [message]})
    
    # Ensure columns match the original file exactly before appending
    new_data = new_data[df_template.columns]
    # Use quoting to handle commas in messages
    new_data.to_csv('spam.csv', mode='a', header=False, index=False, quoting=1)
    
    # Clear the cache so the model retrains with the new data!
    st.cache_resource.clear()

# Setup session state for memory
if 'analyzed_msg' not in st.session_state:
    st.session_state.analyzed_msg = None
if 'prediction' not in st.session_state:
    st.session_state.prediction = None

# --- STREAMLIT WEB INTERFACE ---
st.title("Spam Classifier")
st.write("Powered by TF-IDF and a Balanced Support Vector Machine")

user_message = st.text_area("Message:", placeholder="Paste an email or text message here...")

if st.button("Analyze Message"):
    if user_message.strip() == "":
        st.warning("Please enter a message first!")
    else:
        # Transform and predict
        transformed_msg = cv.transform([user_message])
        prediction = model.predict(transformed_msg)[0].lower()
        
        # Save to session state
        st.session_state.analyzed_msg = user_message
        st.session_state.prediction = prediction

# Show prediction and feedback buttons if message was analyzed
if st.session_state.analyzed_msg:
    st.markdown("---")
    
    # Show prediction
    if st.session_state.prediction == 'spam':
        st.error("This is SPAM!")
    else:
        st.success("This is a normal message (HAM).")
        
    st.write("Was the prediction wrong? Help improve the model:")
    
    # Feedback buttons side-by-side
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Mark as SPAM", use_container_width=True):
            save_feedback(st.session_state.analyzed_msg, 'spam')
            st.success("Saved as SPAM! Model will learn from this.")
            st.session_state.analyzed_msg = None
            st.session_state.prediction = None
            
    with col2:
        if st.button("Mark as HAM", use_container_width=True):
            save_feedback(st.session_state.analyzed_msg, 'ham')
            st.success("Saved as HAM! Model will learn from this.")
            st.session_state.analyzed_msg = None
            st.session_state.prediction = None


# --- DATA ANALYSIS ---
with st.expander("View Data Analysis & Model Metrics"):
    
    st.subheader("Data Overview")
    st.dataframe(sp.head())
    
    # The .astype(str) fixes the PyArrow mixed-type crash!
    st.write(sp.describe().astype(str)) 
    
    st.subheader("Pie Chart")
    fig, ax = plt.subplots(figsize=(8, 8))
    sp['Category'].value_counts().plot(kind='pie', autopct='%1.0f%%', ax=ax)
    ax.set_title('Spam vs Ham')
    st.pyplot(fig)
    
    st.subheader("Model Performance")
    pred = model.predict(x_test_cv)
    
    st.text("Classification Report:")
    st.text(classification_report(y_test, pred))
    
    st.text("Confusion Matrix:")
    st.dataframe(confusion_matrix(y_test, pred))