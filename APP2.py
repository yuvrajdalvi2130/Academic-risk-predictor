# Step 1 : Importing Libraries
import streamlit as st
import numpy as np
import pandas as pd
import pickle
import seaborn as sns
import matplotlib.pyplot as plt


# Step 2 :  TItle and Lable
st.set_page_config(page_title="Academic Risk Dashboard", layout="wide")

st.title(" Student Academic Risk Analysis Dashboard")



# Step 3 : Importing Model 
try:
    with open("physics_academic_risk_model.pkl", "rb") as file:
        model = pickle.load(file)
except:
    st.error(" Model file not found")
    st.stop()



# Step 4 : Input data for prediction
st.sidebar.header(" Student Input Data")

attendance = st.sidebar.slider("Attendance (%)", 40, 100, 75)
assignment = st.sidebar.slider("Assignment Score", 35, 100, 70)
midterm = st.sidebar.slider("Midterm Score", 30, 100, 65)
gpa = st.sidebar.slider("Previous GPA", 4.0, 10.0, 7.0)
study_hours = st.sidebar.slider("Weekly Study Hours", 1, 40, 10)
participation = st.sidebar.slider("Class Participation", 1, 10, 5)

input_data = np.array([[attendance, assignment, midterm, gpa, study_hours, participation]])

features = ["Attendance", "Assignment", "Midterm", "GPA", "Study Hours", "Participation"]

student_df = pd.DataFrame(input_data, columns=features)



# Step 5 : Prediction Model 
prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0]

risk_prob = probability[1] * 100
safe_prob = probability[0] * 100

st.subheader(" Prediction Result")

if prediction == 1:
    st.error(f" Student is AT ACADEMIC RISK")
else:
    st.success(f" Student is NOT at Academic Risk")

st.write(f" **Risk Probability:** {risk_prob:.2f}%")
st.write(f" **Safe Probability:** {safe_prob:.2f}%")

st.subheader(" Academic Risk Level")

st.progress(int(risk_prob))



# Step 6 : Heatmap
st.write("###  Correlation Heatmap (Sample Data)")

sample_data = pd.DataFrame({
    "Attendance": np.random.randint(50, 100, 50),
    "Assignment": np.random.randint(40, 100, 50),
    "Midterm": np.random.randint(35, 100, 50),
    "GPA": np.random.uniform(4, 10, 50),
    "Study Hours": np.random.randint(1, 40, 50),
    "Participation": np.random.randint(1, 10, 50)
})

fig, ax = plt.subplots()
sns.heatmap(sample_data.corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)



# Step 7 : Feature Importance 
st.write("### Feature Importance")

if hasattr(model, "feature_importances_"):
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    st.bar_chart(importance_df.set_index("Feature"))
else:
    st.info("Feature importance not available for this model")
