# ✅ Updated app.py with profile route and user data passed to templates
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import mysql.connector
from mysql.connector import Error
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle
import json
import os

# Load the trained model
MODEL_PATH = 'student_risk_model.pkl'
if not os.path.exists(MODEL_PATH):
    print("Training new model...")
    # Load and preprocess data
    df = pd.read_csv('Students Performance Dataset.csv')
    features = ['Attendance (%)', 'Midterm_Score', 'Final_Score', 'Assignments_Avg', 
               'Quizzes_Avg', 'Participation_Score', 'Projects_Score', 
               'Study_Hours_per_Week', 'Stress_Level (1-10)', 'Sleep_Hours_per_Night']
    
    df['At_Risk'] = df['Grade'].isin(['F', 'D']).astype(int)
    X = df[features]
    y = df['At_Risk']
    
    # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    
    # Save the model
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
else:
    print("Loading existing model...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Database connection
try:
    db = mysql.connector.connect(
        host="localhost",
        user="root",
        password="Rajani82",
        database="educational_data"
    )
    print("✅ MySQL connection established.")
except Error as e:
    print("❌ Error connecting to MySQL:", e)

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        cursor = db.cursor(dictionary=True)
        query = "SELECT * FROM users WHERE email = %s AND password = %s"
        cursor.execute(query, (email, password))
        user = cursor.fetchone()
        cursor.close()

        if user:
            session['user_id'] = user['id']
            session['email'] = user['email']
            session['name'] = user.get('name', 'John Doe')
            session['photo'] = user.get('photo', 'https://randomuser.me/api/portraits/men/32.jpg')
            return redirect(url_for('home'))
        else:
            flash("Invalid credentials.", "error")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for('login'))

@app.route('/home')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('home.html', name=session.get('name'), email=session.get('email'), photo=session.get('photo'))

@app.route('/profile')
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('profile.html', name=session.get('name'), email=session.get('email'), photo=session.get('photo'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if password != confirm_password:
            flash("Passwords do not match.")
            return render_template('signup.html')

        try:
            cursor = db.cursor(dictionary=True)
            cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
            if cursor.fetchone():
                flash("Email already registered.")
                return render_template('signup.html')
            cursor.execute("INSERT INTO users (email, password) VALUES (%s, %s)", (email, password))
            db.commit()
            flash("Account created. Please login.")
            return redirect(url_for('login'))
        except Error as e:
            print("Database error:", e)
            flash("Error occurred. Try again.")
    return render_template('signup.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # Get model predictions for all students
    df = pd.read_csv('Students Performance Dataset.csv')
    features = ['Attendance (%)', 'Midterm_Score', 'Final_Score', 'Assignments_Avg', 
               'Quizzes_Avg', 'Participation_Score', 'Projects_Score', 
               'Study_Hours_per_Week', 'Stress_Level (1-10)', 'Sleep_Hours_per_Night']
    
    X = df[features]
    predictions = model.predict_proba(X)[:, 1]
    
    # Prepare data for visualization
    df['Risk_Score'] = predictions
    df['At_Risk'] = df['Grade'].isin(['F', 'D'])
    
    # Calculate statistics
    total_students = len(df)
    at_risk_count = df['At_Risk'].sum()
    risk_percentage = (at_risk_count / total_students) * 100
    
    # Get top 5 at-risk students
    top_risk_students = df.sort_values('Risk_Score', ascending=False).head(5)
    
    # Get feature importances
    feature_importances = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return render_template('Dashboard.html',
                         total_students=total_students,
                         at_risk_count=at_risk_count,
                         risk_percentage=risk_percentage,
                         top_risk_students=top_risk_students.to_dict('records'),
                         feature_importances=feature_importances.to_dict('records'))

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        data = request.json
        
        # Create feature vector from input data
        features = ['Attendance (%)', 'Midterm_Score', 'Final_Score', 'Assignments_Avg', 
                   'Quizzes_Avg', 'Participation_Score', 'Projects_Score', 
                   'Study_Hours_per_Week', 'Stress_Level (1-10)', 'Sleep_Hours_per_Night']
        
        feature_vector = []
        for feature in features:
            feature_vector.append(float(data.get(feature, 0)))
        
        # Make prediction
        risk_score = model.predict_proba([feature_vector])[0][1]
        
        return jsonify({
            'risk_score': float(risk_score),
            'prediction': 'At Risk' if risk_score >= 0.5 else 'Not At Risk'
        })

@app.route('/students')
def students():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # Load and preprocess data
    df = pd.read_csv('Students Performance Dataset.csv')
    features = ['Attendance (%)', 'Midterm_Score', 'Final_Score', 'Assignments_Avg', 
               'Quizzes_Avg', 'Participation_Score', 'Projects_Score', 
               'Study_Hours_per_Week', 'Stress_Level (1-10)', 'Sleep_Hours_per_Night']
    
    # Make predictions
    X = df[features]
    predictions = model.predict_proba(X)[:, 1]
    
    # Add predictions to dataframe
    df['Risk_Score'] = predictions
    df['Prediction'] = model.predict(X)
    df['Prediction'] = df['Prediction'].map({1: 'At Risk', 0: 'Not At Risk'})
    
    # Prepare data for display
    students_data = df[['Student_ID', 'First_Name', 'Last_Name', 'Department', 
                       'Attendance (%)', 'Midterm_Score', 'Final_Score', 
                       'Assignments_Avg', 'Quizzes_Avg', 'Risk_Score', 
                       'Prediction', 'Grade']].to_dict('records')
    
    return render_template('Students.html', students=students_data)

@app.route('/reports')
def reports():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('Reports.html')

@app.route('/settings')
def settings():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('Settings.html')

@app.route('/help_page')
def help_page():
    return render_template('help.html')

# Add route for student details
@app.route('/student/<student_id>')
def student_details(student_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # Load student data
    df = pd.read_csv('Students Performance Dataset.csv')
    student = df[df['Student_ID'] == student_id].iloc[0]
    
    # Prepare student data
    student_data = {
        'id': student['Student_ID'],
        'name': f"{student['First_Name']} {student['Last_Name']}",
        'department': student['Department'],
        'attendance': student['Attendance (%)'],
        'midterm': student['Midterm_Score'],
        'final': student['Final_Score'],
        'assignments': student['Assignments_Avg'],
        'quizzes': student['Quizzes_Avg'],
        'participation': student['Participation_Score'],
        'projects': student['Projects_Score'],
        'study_hours': student['Study_Hours_per_Week'],
        'stress_level': student['Stress_Level (1-10)'],
        'sleep_hours': student['Sleep_Hours_per_Night'],
        'grade': student['Grade']
    }
    
    # Make prediction
    features = ['Attendance (%)', 'Midterm_Score', 'Final_Score', 'Assignments_Avg', 
               'Quizzes_Avg', 'Participation_Score', 'Projects_Score', 
               'Study_Hours_per_Week', 'Stress_Level (1-10)', 'Sleep_Hours_per_Night']
    
    feature_vector = [student[feature] for feature in features]
    risk_score = model.predict_proba([feature_vector])[0][1]
    prediction = 'At Risk' if risk_score >= 0.5 else 'Not At Risk'
    
    return render_template('StudentDetails.html', 
                         student=student_data,
                         risk_score=risk_score,
                         prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
