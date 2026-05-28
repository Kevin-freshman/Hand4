"""
DexHand2.0 视觉发送端：MediaPipe 手部关键点 -> 五指弯曲度 [0,1] -> UDP JSON。
与 retarget_IMU02.py 配套，默认 127.0.0.1:9999。
"""
import json
import socket
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SCRIPT_DIR = Path(__file__).resolve().parent

UDP_IP = "127.0.0.1"
UDP_PORT = 9999
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def resolve_landmarker_task() -> str:
    candidates = [
        SCRIPT_DIR / "hand_landmarker.task",
        Path(r"f:\SW\Hand5\urdf\hand_landmarker.task"),
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError(
        "未找到 hand_landmarker.task，请放到本目录或 Hand5/urdf/ 下。"
    )


def calculate_angle(a, b, c):
    """计算三点 a-b-c 夹角，映射为 0(伸直)~1(弯曲)。"""
    v1 = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    v2 = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    dot = np.dot(v1, v2)
    cosine_angle = np.clip(dot / (norm1 * norm2), -1.0, 1.0)
    degree = np.degrees(np.arccos(cosine_angle))
    return float(np.interp(degree, [90, 170], [1.0, 0.0]))


def get_finger_flexions(landmarks):
    thumb = calculate_angle(landmarks[2], landmarks[3], landmarks[4])
    index = calculate_angle(landmarks[5], landmarks[6], landmarks[7])
    middle = calculate_angle(landmarks[9], landmarks[10], landmarks[11])
    ring = calculate_angle(landmarks[13], landmarks[14], landmarks[15])
    pinky = calculate_angle(landmarks[17], landmarks[18], landmarks[19])
    return [thumb, index, middle, ring, pinky]


def draw_landmarks_manual(image, landmarks):
    height, width, _ = image.shape
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17),
    ]
    points = []
    for lm in landmarks:
        px, py = int(lm.x * width), int(lm.y * height)
        points.append((px, py))
        cv2.circle(image, (px, py), 4, (0, 255, 0), -1)
    for start, end in connections:
        cv2.line(image, points[start], points[end], (255, 0, 0), 2)


latest_result = None


def on_result(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result


def main():
    task_path = resolve_landmarker_task()
    base_options = python.BaseOptions(model_asset_path=task_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        result_callback=on_result,
    )

    with vision.HandLandmarker.create_from_options(options) as detector:
        cap = cv2.VideoCapture(0)
        print(f"[DexHand2.0] 发送端已启动 -> {UDP_IP}:{UDP_PORT}")
        print(f"[DexHand2.0] 模型: {task_path}")
        print("[DexHand2.0] 请同时运行 urdf/retarget_IMU02.py 接收仿真")

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            detector.detect_async(mp_image, int(time.time() * 1000))

            display_frame = frame.copy()
            if latest_result and latest_result.hand_landmarks:
                landmarks = latest_result.hand_landmarks[0]
                draw_landmarks_manual(display_frame, landmarks)
                flexions = get_finger_flexions(landmarks)
                data_str = json.dumps(flexions)
                sock.sendto(data_str.encode(), (UDP_IP, UDP_PORT))
                cv2.putText(
                    display_frame,
                    f"Send: {data_str}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("DexHand2.0 Vision Sender", cv2.flip(display_frame, 1))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
