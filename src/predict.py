import numpy as np
import pickle

# Load model
with open("../models/sonar_model.pkl", "rb") as file:
    model = pickle.load(file)

print()
print("Enter 60 sonar values separated by spaces")
print()

input_data = list(map(float, input().split()))

if len(input_data) != 60:
    print("Error: Please enter exactly 60 values")
    exit()

input_array = np.asarray(input_data)
input_array = input_array.reshape(1, -1)

prediction = model.predict(input_array)

print()

if prediction[0] == "R":
    print("Prediction : ROCK")
else:
    print("Prediction : MINE")