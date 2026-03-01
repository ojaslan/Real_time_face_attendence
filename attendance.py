import csv
import os
from datetime import datetime

def mark_attendance(name):

    file_exists = os.path.isfile("attendance.csv")

    with open("attendance.csv", "a+", newline="") as f:
        f.seek(0)
        data = f.read()

        if name not in data:
            writer = csv.writer(f)

            if not file_exists:
                writer.writerow(["Name", "Date", "Time"])

            now = datetime.now()
            date = now.strftime("%Y-%m-%d")
            time = now.strftime("%H:%M:%S")

            writer.writerow([name, date, time])
            print(f"{name} marked present.")
