from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load Files
model = joblib.load("student_grade_predictor.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:
        # 1. Read raw form values

        age = int(request.form['age'])
        gender = request.form['gender']
        school_type = request.form['school_type']
        parent_education = request.form['parent_education']
        study_hours = float(request.form['study_hours'])
        attendance = float(request.form['attendance'])
        internet_access = request.form['internet_access']
        travel_time = request.form['travel_time']
        extra_activities = request.form['extra_activities']
        study_method = request.form['study_method']

        # 2. Encode categorical values
        gender = label_encoders['gender'].transform([gender])[0]
        school_type = label_encoders['school_type'].transform([school_type])[0]
        parent_education = label_encoders['parent_education'].transform([parent_education])[0]
        internet_access = label_encoders['internet_access'].transform([internet_access])[0]
        travel_time = label_encoders['travel_time'].transform([travel_time])[0]
        extra_activities = label_encoders['extra_activities'].transform([extra_activities])[0]
        study_method = label_encoders['study_method'].transform([study_method])[0]

        # 3. Build DataFrame (column names must match training data exactly)
        sample = pd.DataFrame([{
            'age': age,
            'gender': gender,
            'school_type': school_type,
            'parent_education': parent_education,
            'study_hours': study_hours,
            'attendance_percentage': attendance,
            'internet_access': internet_access,
            'travel_time': travel_time,
            'extra_activities': extra_activities,
            'study_method': study_method
        }])

        # 4. Scale and predict
        sample_scaled = scaler.transform(sample)

        prediction = model.predict(sample_scaled)

        predicted_grade = label_encoders['final_grade'].inverse_transform(prediction)

        return render_template(
            'index.html',
            prediction=predicted_grade[0].upper()
        )

    except Exception as e:
        return render_template(
            'index.html',
            error="Something went wrong. Please check your inputs and try again."
        )
    
if __name__ == "__main__":
    app.run(debug=True)