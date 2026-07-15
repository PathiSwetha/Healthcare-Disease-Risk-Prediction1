from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("models/logistic_model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict")
def predict():
    return render_template("predict.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/prediction", methods=["POST"])
def prediction():

    gender = request.form["gender"]
    age = float(request.form["age"])
    hypertension = int(request.form["hypertension"])
    heart_disease = int(request.form["heart_disease"])
    ever_married = request.form["ever_married"]
    work_type = request.form["work_type"]
    residence = request.form["Residence_type"]
    glucose = float(request.form["avg_glucose_level"])
    bmi = float(request.form["bmi"])
    smoking = request.form["smoking_status"]

    gender = {"Male":1,"Female":0,"Other":2}[gender]
    ever_married = {"Yes":1,"No":0}[ever_married]

    work = {
        "Private":2,
        "Self-employed":3,
        "Govt_job":0,
        "children":1,
        "Never_worked":4
    }

    residence_map = {
        "Urban":1,
        "Rural":0
    }

    smoke = {
        "never smoked":2,
        "formerly smoked":1,
        "smokes":3,
        "Unknown":0
    }

    data = pd.DataFrame([[

        gender,
        age,
        hypertension,
        heart_disease,
        ever_married,
        work[work_type],
        residence_map[residence],
        glucose,
        bmi,
        smoke[smoking]

    ]],

    columns=[
        "gender",
        "age",
        "hypertension",
        "heart_disease",
        "ever_married",
        "work_type",
        "Residence_type",
        "avg_glucose_level",
        "bmi",
        "smoking_status"
    ])

    data = scaler.transform(data)

    pred = model.predict(data)[0]

    prob = model.predict_proba(data)[0][pred]*100

    if pred==1:

        result="⚠ High Disease Risk"

        color="red"

        recommendation=[

            "Consult Doctor Immediately",

            "Regular Health Checkup",

            "Maintain Healthy Diet",

            "Exercise Daily",

            "Monitor Blood Pressure"

        ]

    else:

        result="✅ Low Disease Risk"

        color="green"

        recommendation=[

            "Maintain Healthy Lifestyle",

            "Regular Exercise",

            "Balanced Diet",

            "Annual Health Screening",

            "Stay Hydrated"

        ]

    return render_template(

        "result.html",

        prediction=result,

        probability=round(prob,2),

        color=color,

        recommendation=recommendation

    )


if __name__=="__main__":
    app.run(debug=True)
