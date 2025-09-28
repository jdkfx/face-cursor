# カメラ映像に「顔があるか」を判定し、ターミナルに出力します。
# 0.5秒間隔（既定）で True/False を表示します。
# 例:
#   2025-09-28 16:00:00 : True
#   2025-09-28 16:00:01 : False

import cv2
import time
import argparse
from datetime import datetime

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=0.5,
                        help="出力間隔（秒）: 0.5 または 1.0 など")
    args = parser.parse_args()

    # HaarCascade の分類器（OpenCV 同梱）
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # macOS は AVFoundation バックエンドが安定
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print("エラー: カメラを開けません。権限やデバイス番号を確認してください。")
        return

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"{ts} : False")
                time.sleep(args.interval)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                                  minNeighbors=5, minSize=(60, 60))

            has_face = len(faces) > 0
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"{ts} : {has_face}")

            time.sleep(args.interval)

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()

if __name__ == "__main__":
    main()
