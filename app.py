import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open('kmeans_model.pkl','rb'))
scaler = pickle.load(open('scaler.pkl','rb'))

st.title("🧠 Customer Segmentation (K-Means)")

st.write("Enter customer details:")

income = st.number_input("Annual Income")
purchase = st.number_input("Purchase Amount")
frequency = st.number_input("Purchase Frequency")
loyalty = st.number_input("Loyalty Score")

if st.button("Predict Cluster"):
    data = np.array([[income, purchase, frequency, loyalty]])
    
    data_scaled = scaler.transform(data)
    cluster = model.predict(data_scaled)

    st.success(f"Customer belongs to Cluster: {cluster[0]}")