from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
with open("model/model.pkl",  "rb") as f: model  = pickle.load(f)
with open("model/scaler.pkl", "rb") as f: scaler = pickle.load(f)

def get_grade(score):
    if score >= 90: return "A+", "Outstanding! Keep it up! 🏆"
    if score >= 80: return "A",  "Excellent work! 🌟"
    if score >= 70: return "B",  "Good job! Room to improve. 📈"
    if score >= 60: return "C",  "Average. Study more! 📚"
    if score >= 50: return "D",  "Below average. Focus harder! 💪"
    return "F", "At risk. Seek help immediately! 🚨"

def get_tips(study_hours, attendance, sleep_hours, assignments_done):
    tips = []
    if study_hours < 4:
        tips.append("📖 Increase study hours to at least 4–6 hours daily")
    if attendance < 75:
        tips.append("🏫 Attendance below 75% — try to attend more classes")
    if sleep_hours < 6:
        tips.append("😴 Sleep at least 7–8 hours for better retention")
    if assignments_done < 70:
        tips.append("📝 Complete more assignments — they reinforce learning")
    if not tips:
        tips.append("✅ You're on the right track! Maintain consistency")
    return tips

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        study_hours      = float(data["study_hours"])
        attendance       = float(data["attendance"])
        prev_score       = float(data["prev_score"])
        sleep_hours      = float(data["sleep_hours"])
        assignments_done = float(data["assignments_done"])

        features = np.array([[study_hours, attendance, prev_score, sleep_hours, assignments_done]])
        scaled   = scaler.transform(features)
        score    = float(np.clip(model.predict(scaled)[0], 0, 100))

        grade, message = get_grade(score)
        tips = get_tips(study_hours, attendance, sleep_hours, assignments_done)

        return jsonify({
            "score":   round(score, 1),
            "grade":   grade,
            "message": message,
            "tips":    tips,
            "success": True
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)