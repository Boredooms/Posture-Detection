# 🧍 Posture Detection Module 🧍

Welcome to the Posture Detection module! This tool is like having a personal posture coach who helps you stand tall and look confident during your presentations. No more slouching!

## 🤔 How It Works

This module uses the powerful **MediaPipe** library to map out the key points of your body (your joints and limbs). It then uses two proven ergonomic assessment methods, **REBA (Rapid Entire Body Assessment)** and **RULA (Rapid Upper Limb Assessment)**, to score your posture. The scores tell you how good (or bad!) your posture is and where you can improve.

## 🚀 Get Started

Ready to fix your posture and present like a pro? Follow these simple steps.

### 1. Open Your Terminal

Navigate to this directory in your terminal:

```bash
cd "c:\College Assignment\MockPitch 2\Posture"
```

### 2. Create the Virtual Environment

Let's create a clean, isolated space for our Python packages.

```bash
python -m venv .venv
```

### 3. Activate the Environment

Now, let's activate our new environment.

```bash
# On Windows
.venv\Scripts\activate
```

### 4. Install the Goodies

Time to install all the necessary libraries.

```bash
pip install -r requirements.txt
```

### 5. Run the Magic! 🪄

Let's see that posture! Run the `pose.py` script.

```bash
python pose.py
```

A window will appear showing your webcam feed with your posture score. Try slouching and then sitting up straight to see how the score changes in real-time!

## 📊 Logging

This module logs your posture data to a file named `posture_log.csv`. Each time you run the script, the old log file is deleted and a new one is created. The CSV file contains the following columns:

*   **Timestamp**: The date and time of the log entry.
*   **FPS**: The frames per second of the video feed.
*   **Good Time (s)**: The total time in seconds that you have maintained good posture.
*   **Bad Time (s)**: The total time in seconds that you have maintained bad posture.
*   **RULA Score**: The RULA score for your posture.
*   **REBA Score**: The REBA score for your posture.
*   **Neck Angle**: The angle of your neck.
*   **Shoulder Alignment**: The alignment of your shoulders.
*   **Tilt Status**: Whether your head is tilted.
*   **Is Good Posture**: Whether your posture is considered good or not.