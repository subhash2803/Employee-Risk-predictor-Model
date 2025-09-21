# 🎓 Student Performance Risk Predictor

An AI-powered dashboard that predicts whether a student is **at academic risk** using internal assessments, attendance, and past academic performance.

---

## ✅ Features

- 📂 Upload student data as a CSV
- 🧠 Predict which students are at risk using a trained machine learning model
- 📊 Visual risk summary with bar chart
- 📈 Personalized insights for educators and students

---

## 📁 Project Folder Structure

```
student_risk_predictor/
├── app.py               ← Streamlit dashboard app
├── model.pkl            ← Trained Random Forest ML model
├── student_data.csv     ← Sample student dataset
├── requirements.txt     ← Required Python libraries
├── README.md            ← This file
```

---

## 🚀 How to Run the App

1. **Install dependencies**
   ```
   pip install -r requirements.txt
   ```

2. **Run the Streamlit app**
   ```
   streamlit run app.py
   ```

3. **Open in browser**
   Go to: [http://localhost:8501](http://localhost:8501)

---

## 🔍 ML Model Info

- Model: `RandomForestClassifier` from scikit-learn
- Features used:
  - IA1, IA2, IA3 (internal assessments)
  - Attendance (%)
  - Assignment Score
  - Previous GPA
- Target: `At_Risk` (Yes/No → 1/0)

---

## 🎯 Objective

Enable teachers and admins to take timely action on students predicted to be **at risk**, with visual feedback and predictions to support intervention strategies.

---

🏆 Built for AI Track Competition — 2025
