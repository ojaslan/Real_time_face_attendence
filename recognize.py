import streamlit as st
import cv2
import numpy as np
import pickle
import os
import pandas as pd
from datetime import datetime
from uniface.detection import RetinaFace

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Smart AI Attendance",
    page_icon="🎓",
    layout="wide"
)

# ---------------- CONSTANTS ----------------
ENCODING_FILE = "encodings.pkl"
ATTENDANCE_FILE = "attendance.csv"
THRESHOLD = 0.45

detector = RetinaFace()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.big-title {
    font-size:40px !important;
    font-weight:700;
}
.metric-card {
    background-color:#111;
    padding:20px;
    border-radius:12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<p class="big-title">🎓 Smart Face Attendance Dashboard</p>',
            unsafe_allow_html=True)
st.markdown("AI Powered by RetinaFace + Custom Embeddings")
st.markdown("---")

# ---------------- LOAD ENCODINGS ----------------
if os.path.exists(ENCODING_FILE):
    with open(ENCODING_FILE, "rb") as f:
        known_encodings = pickle.load(f)
else:
    known_encodings = {}

# ---------------- EMBEDDING FUNCTION ----------------
def get_embedding(face_img):
    face_img = cv2.resize(face_img, (160, 160))
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    hist = cv2.calcHist([gray], [0], None, [128], [0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    edges = cv2.Canny(gray, 100, 200)
    edge_hist = cv2.calcHist([edges], [0], None, [64], [0, 256])
    edge_hist = cv2.normalize(edge_hist, edge_hist).flatten()

    return np.concatenate([hist, edge_hist])

# ---------------- MARK ATTENDANCE ----------------
def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")

    if os.path.exists(ATTENDANCE_FILE):
        df = pd.read_csv(ATTENDANCE_FILE)
        if name in df[df["Date"] == today]["Name"].values:
            return

    new_entry = pd.DataFrame({
        "Name": [name],
        "Date": [today],
        "Time": [datetime.now().strftime("%H:%M:%S")]
    })

    if os.path.exists(ATTENDANCE_FILE):
        new_entry.to_csv(ATTENDANCE_FILE, mode="a", header=False, index=False)
    else:
        new_entry.to_csv(ATTENDANCE_FILE, index=False)

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Control Panel")

if st.sidebar.button("🔄 Retrain Model"):
    os.system("python train.py")
    st.sidebar.success("Training Completed!")

if st.sidebar.button("🗑 Clear Attendance"):
    if os.path.exists(ATTENDANCE_FILE):
        os.remove(ATTENDANCE_FILE)
        st.sidebar.success("Attendance Cleared!")

page = st.sidebar.radio("Navigation",
                        ["📸 Live Recognition", "📊 Attendance Records"])

# ---------------- LIVE RECOGNITION ----------------
if page == "📸 Live Recognition":

    col1, col2 = st.columns([2,1])

    with col2:
        st.subheader("System Status")
        st.metric("Registered Students", len(known_encodings))
        st.metric("Matching Threshold", THRESHOLD)

    run = st.toggle("Start Camera")

    FRAME_WINDOW = col1.image([])

    if run:
        cap = cv2.VideoCapture(0)

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Camera Error!")
                break

            faces = detector.detect(frame)

            for face_obj in faces:
                x1, y1, x2, y2 = map(int, face_obj.bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = max(0, x2), max(0, y2)

                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                embedding = get_embedding(face)

                name = "Unknown"
                min_distance = float("inf")

                for person_name, known_embedding in known_encodings.items():
                    distance = np.linalg.norm(known_embedding - embedding)
                    if distance < min_distance:
                        min_distance = distance
                        name = person_name

                if min_distance > THRESHOLD:
                    name = "Unknown"
                    color = (0,0,255)
                else:
                    color = (0,255,0)
                    mark_attendance(name)

                confidence = round(1 - min_distance, 2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame,
                            f"{name} | Conf: {confidence}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2)

            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        cap.release()

# ---------------- ATTENDANCE RECORDS ----------------
elif page == "📊 Attendance Records":

    st.subheader("Attendance Dashboard")

    if os.path.exists(ATTENDANCE_FILE):
        df = pd.read_csv(ATTENDANCE_FILE)

        col1, col2 = st.columns(2)
        col1.metric("Total Records", len(df))
        col2.metric("Unique Students", df["Name"].nunique())

        st.dataframe(df, use_container_width=True)

        st.download_button(
            "⬇ Download CSV",
            df.to_csv(index=False),
            file_name="attendance.csv",
            mime="text/csv"
        )
    else:
        st.info("No attendance recorded yet.")
