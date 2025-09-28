import os
# ログ抑制（必要に応じて）
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["GLOG_minloglevel"] = "3"
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass

import cv2
import numpy as np
import mediapipe as mp
from pynput.mouse import Controller
from pynput import keyboard
import time

# ===== 調整パラメータ =====
SENSITIVITY = 700.0   # 相対移動の感度（大きいほどよく動く）
DEADZONE_N  = 0.02     # デッドゾーン（0..1 の正規化座標で判定）
SMOOTHING   = 0.7      # 0..1（大きいほど滑らか・やや遅くなる）
SKIP        = 1        # 0=毎フレーム検出, 1=1枚おき, 2=2枚おき ...（軽量化）
SHOW_WINDOW = True     # 鏡像プレビューを表示（False で更に軽量）

# ===== 初期化 =====
mouse = Controller()
running = True
calib = None                # (xn, yn) 正規化した基準位置
vel = np.array([0.0, 0.0])  # 平滑化用

mp_fd = mp.solutions.face_detection

def on_press(key):
    global running, calib
    if key == keyboard.Key.esc:
        running = False
        return False
    if key == keyboard.Key.space:
        calib = None  # 次の検出で現在位置を中心に再設定

def nose_from_bbox(bbox, w, h):
    """顔のバウンディングボックスから鼻の近似点（画面座標, int）を返す。"""
    x, y, bw, bh = bbox.xmin, bbox.ymin, bbox.width, bbox.height
    cx = (x + bw/2.0) * w
    cy = (y + bh*0.55) * h  # 顔中心よりやや下を鼻の近似とする
    return int(cx), int(cy)

def open_cam():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  320)  # 低解像度で軽量化
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    return cap

def main():
    global calib, vel, running

    keyboard.Listener(on_press=on_press).start()

    cap = open_cam()
    if not cap.isOpened():
        print("エラー: カメラを開けません。権限やデバイス番号を確認してください。")
        return

    # 連続失敗時の再接続対策
    fail_count = 0
    FAIL_LIMIT = 5

    with mp_fd.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        i = 0
        while running and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                fail_count += 1
                if fail_count >= FAIL_LIMIT:
                    cap.release()
                    time.sleep(0.3)
                    cap = open_cam()
                    fail_count = 0
                continue
            fail_count = 0

            # 鏡像
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # 間引き
            i += 1
            do_infer = (i % (SKIP + 1) == 0)

            nose_px = None
            if do_infer:
                res = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if res.detections:
                    # 最大の顔を使用
                    det = max(res.detections, key=lambda d: d.location_data.relative_bounding_box.width * d.location_data.relative_bounding_box.height)
                    bbox = det.location_data.relative_bounding_box
                    nose_px = nose_from_bbox(bbox, w, h)

                    # キャリブレーション（初回）
                    if calib is None and nose_px is not None:
                        calib = (nose_px[0] / w, nose_px[1] / h)

                    # 可視化
                    if SHOW_WINDOW:
                        x = int(bbox.xmin * w); y = int(bbox.ymin * h)
                        bw = int(bbox.width * w); bh = int(bbox.height * h)
                        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 1)
                        cv2.circle(frame, nose_px, 4, (0, 0, 255), -1)

            # ===== マウス移動（相対） =====
            if nose_px is not None and calib is not None:
                xn, yn = nose_px[0] / w, nose_px[1] / h
                dx = xn - calib[0]
                dy = yn - calib[1]

                # デッドゾーン
                if abs(dx) < DEADZONE_N: dx = 0.0
                if abs(dy) < DEADZONE_N: dy = 0.0

                # 平滑化
                vel = SMOOTHING * vel + (1.0 - SMOOTHING) * np.array([dx, dy])

                # 鏡像基準なので方向は直感どおり（左へ頭→左へ移動）
                mouse.move(int(vel[0] * SENSITIVITY), int(vel[1] * SENSITIVITY))
            else:
                # 顔をロスト中は速度を減衰
                vel *= 0.85

            if SHOW_WINDOW:
                if calib is not None:
                    cv2.circle(frame, (int(calib[0]*w), int(calib[1]*h)), 5, (255, 0, 0), 2)  # 中心表示
                cv2.putText(frame, "ESC: 終了  SPACE: 中心を再設定",
                            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
                cv2.imshow("ヘッドマウス（FaceDetection・軽量）", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

    cap.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
