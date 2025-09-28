# 鏡像カメラ映像に「鼻・左右目の中心・口の中央」を赤点で表示します。

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["GLOG_minloglevel"] = "3"

import cv2
import numpy as np
import mediapipe as mp

# MediaPipe FaceMesh のランドマーク番号
NOSE_TIP_IDX = 1
RIGHT_EYE_IDX = [33, 133, 159, 145]     # 右目周辺
LEFT_EYE_IDX  = [263, 362, 386, 374]    # 左目周辺
MOUTH_CENTER_IDX = [13, 14]             # 上唇中央・下唇中央 → 平均を口の中心とする

def avg_point(landmarks, idx_list, w, h):
    pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in idx_list], dtype=np.float32)
    m = pts.mean(axis=0)
    return int(m[0]), int(m[1])

def main():
    mp_face = mp.solutions.face_mesh

    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("エラー: カメラを開けません。権限やデバイス番号を確認してください。")
        return

    with mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as face:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # 鏡像
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face.process(rgb)

            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark

                # 鼻
                nose = (int(lm[NOSE_TIP_IDX].x * w), int(lm[NOSE_TIP_IDX].y * h))
                cv2.circle(frame, nose, 6, (0, 0, 255), -1)

                # 右目・左目の中心
                right_eye = avg_point(lm, RIGHT_EYE_IDX, w, h)
                left_eye  = avg_point(lm, LEFT_EYE_IDX,  w, h)
                cv2.circle(frame, right_eye, 6, (0, 0, 255), -1)
                cv2.circle(frame, left_eye,  6, (0, 0, 255), -1)

                # 唇の中央（上唇・下唇の平均）
                mouth_center = avg_point(lm, MOUTH_CENTER_IDX, w, h)
                cv2.circle(frame, mouth_center, 6, (0, 0, 255), -1)

            cv2.putText(frame, "ESC: 終了", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.imshow("顔ランドマーク（シンプル）", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
