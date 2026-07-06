import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('titanic_model.pkl')
scaler= joblib.load('titanic_scaler.pkl')
encoder= joblib.load('titanic_encoder.pkl')

#title of the app
st.title("Titanic Survival Prediction")
#user enter details
st.header("Enter Passenger Details")

# Create input fields for passenger details
pclass = st.selectbox("Passenger Class", options=[1, 2, 3])
sex = st.selectbox("Sex", options=["male", "female"])
age = st.number_input("Age", min_value=0, max_value=100, value=25)
sibsp = st.slider("Number of Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
parch = st.slider("Number of Parents/Children Aboard", min_value=0, max_value=10, value=0)
fare = st.slider("Fare", min_value=0.0, max_value=500.0, value=35.0)
embarked = st.selectbox("Port of Embarkation", options=["S", "C", "Q"])

#encoding
sex_encoded = 1 if sex == "male" else 0
#embarked encoding
embarked_Q = 1 if embarked == "Q" else 0
embarked_S = 1 if embarked == "S" else 0

# Create a DataFrame for the input data
input_data = pd.DataFrame({
    "pclass": [pclass],
    "sex": [sex_encoded],
    "age": [age],
    "sibsp": [sibsp],
    "parch": [parch],
    "fare": [fare],
    "embarked_Q": [embarked_Q],
    "embarked_S": [embarked_S]
})

#scaling and prediction
if st.button("Predict Survival"):
    # Scale the input data
    input_data_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_data_scaled)
    
    # Display the result
    if prediction[0] == 1:
        st.success("The passenger is likely to survive.")
    else:
        st.error("The passenger is unlikely to survive.")