import cv2

# macOS では AVFoundation バックエンドが安定する場合がある
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("エラー: カメラを開けませんでした。インデックスを 1/2 に変更するか、システム環境設定のカメラ権限を確認してください。")
else:
    print("カメラを正常に開きました。ESC キーで終了できます。")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("エラー: フレームを読み取れませんでした。")
            break
        frame = cv2.flip(frame, 1)  # 鏡映しにする
        cv2.imshow("カメラテスト", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC キーで終了
            break

cap.release()
cv2.destroyAllWindows()
