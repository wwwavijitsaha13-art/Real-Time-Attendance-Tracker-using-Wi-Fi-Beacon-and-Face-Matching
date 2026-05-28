# Real-Time Attendance Tracker using Wi-Fi Beacon and Face Matching

This project is a real-time attendance tracking system that leverages Wi-Fi beacon scanning and face recognition to automate the attendance process.

## Features

- **Face Recognition:** Identifies students and teachers using computer vision.
- **Wi-Fi Beacon Tracking:** Uses Wi-Fi fingerprints (BSSID) to verify user location.
- **Role-Based Access:** Different interfaces for students, teachers, and admins.
- **Attendance Records:** Logs attendance with timestamps, IP addresses, and status.
- **Classroom Management:** Teachers can set up classroom Wi-Fi fingerprints and allowed IP ranges.

## Tech Stack

- **Backend:** Flask (Python)
- **Database:** SQLite
- **Computer Vision:** OpenCV, face_recognition, mediapipe
- **Networking:** pywifi
- **PDF Generation:** reportlab

## Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Avigyan-Das/Real-Time-Attendance-Tracker-using-Wi-Fi-Beacon-and-Face-Matching.git
    cd Real-Time-Attendance-Tracker-using-Wi-Fi-Beacon-and-Face-Matching
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the application:**
    ```bash
    python app.py
    ```

## Usage

-   **Admin:** Manage users and settings.
-   **Teacher:** Create classroom policies and view attendance.
-   **Student:** Mark attendance via face matching and Wi-Fi verification.

## License

MIT License
