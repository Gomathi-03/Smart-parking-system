from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# Load parking dataset
data = pd.read_csv("parking_data.csv")

# Convert day names into numbers
encoder = LabelEncoder()
data["Day"] = encoder.fit_transform(data["Day"])

# Input features
X = data[["Day", "Hour"]]

# Output/target
y = data["OccupiedSlots"]

# Create and train machine learning model
model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# Total parking capacity
TOTAL_SLOTS = 80


@app.route("/", methods=["GET", "POST"])
def home():

    occupied = None
    available = None
    slots = []

    if request.method == "POST":

        day = request.form["day"]
        hour = int(request.form["hour"])

        # Convert selected day into number
        day_num = encoder.transform([day])[0]

        # Predict occupied slots
        occupied = int(
            round(model.predict([[day_num, hour]])[0])
        )

        # Keep prediction between 0 and 80
        occupied = max(0, min(TOTAL_SLOTS, occupied))

        # Calculate available slots
        available = TOTAL_SLOTS - occupied

        # Create parking slots
        slots = (
            ["Occupied"] * occupied
            + ["Available"] * available
        )

    return render_template(
        "index.html",
        occupied=occupied,
        available=available,
        slots=slots
    )


if __name__ == "__main__":
    app.run(debug=True)