import streamlit as st
import numpy as np
import pickle

# Load model

with open("../models/sonar_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("Sonar Rock vs Mine Prediction")

st.write(
    "Enter 60 sonar values separated by commas."
)

user_input = st.text_area(
    "Input",
    height=200
)

if st.button("Predict"):

    try:
        values = [float(x) for x in user_input.split(",")]

        if len(values) != 60:
            st.error("Please enter exactly 60 values")
        else:
            input_array = np.asarray(values).reshape(1, -1)

            prediction = model.predict(input_array)

            if prediction[0] == "R":
                st.success("The object is a ROCK")
            else:
                st.error("The object is a MINE")

    except:
        st.error("Invalid Input")