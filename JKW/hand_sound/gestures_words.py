import cv2
import mediapipe as mp
import pygame
import time

# ---------------- Gesture → Word → MP3 ----------------
GESTURE_MAP = {
    "ROCK":   {"label": "SELAMAT", "mp3": "selamat.mp3"},
    "FIST":   {"label": "BERJUANG", "mp3": "berjuang.mp3"},
    "THUMBS": {"label": "SUKSES",   "mp3": "sukses.mp3"},
}

COOLDOWN_SEC = 1.2

# ---------------- MP3 init ----------------
pygame.mixer.init()
SOUNDS = {
    g: pygame.mixer.Sound(GESTURE_MAP[g]["mp3"])
    for g in GESTURE_MAP
}

def play_sound(gesture):
    pygame.mixer.stop()
    SOUNDS[gesture].play()

# ---------------- MediaPipe ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y

def finger_down(lm, tip, pip):
    return lm[tip].y > lm[pip].y

def is_thumbs_up(lm):
    # Landmarks:
    # wrist = 0
    # thumb: tip=4, ip=3
    # other fingers: tip/pip pairs

    wrist = lm[0]

    # Thumb tip should be noticeably higher than wrist (thumb pointing up)
    thumb_tip = lm[4]
    thumb_ip  = lm[3]

    thumb_up = (thumb_tip.y < wrist.y - 0.10) and (thumb_tip.y < thumb_ip.y)

    # Other fingers should be folded down
    index_down  = finger_down(lm, 8, 6)
    middle_down = finger_down(lm, 12, 10)
    ring_down   = finger_down(lm, 16, 14)
    pinky_down  = finger_down(lm, 20, 18)

    return thumb_up and index_down and middle_down and ring_down and pinky_down


def is_fist(lm):
    return (
        finger_down(lm, 8, 6) and
        finger_down(lm, 12, 10) and
        finger_down(lm, 16, 14) and
        finger_down(lm, 20, 18)
    )

def is_rock_sign(lm):
    return (
        finger_up(lm, 8, 6) and
        finger_up(lm, 20, 18) and
        finger_down(lm, 12, 10) and
        finger_down(lm, 16, 14)
    )

def detect_gesture(lm):
    if is_rock_sign(lm):
        return "ROCK"
    if is_thumbs_up(lm):
        return "THUMBS"
    if is_fist(lm):
        return "FIST"
    return None


# ---------------- Main ----------------
def main():
    cap = cv2.VideoCapture(0)
    last_time = 0
    last_gesture = None

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            gesture = None

            if res.multi_hand_landmarks:
                hand = res.multi_hand_landmarks[0]
                lm = hand.landmark
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                gesture = detect_gesture(lm)

            if gesture:
                label = GESTURE_MAP[gesture]["label"]
                cv2.putText(frame, label, (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 2,
                            (0, 255, 0), 4)
            else:
                cv2.putText(frame, "SHOW HAND SIGN", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (255, 255, 255), 2)

            now = time.time()
            if gesture and (now - last_time) > COOLDOWN_SEC and gesture != last_gesture:
                play_sound(gesture)
                last_time = now
                last_gesture = gesture

            if not gesture:
                last_gesture = None

            cv2.putText(frame,
                        "ROCK=SELAMAT | FIST=BERJUANG | THUMBS=SUKSES",
                        (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)

            cv2.imshow("Hand Sign Motivation", frame)
            if cv2.waitKey(1) & 0xFF in [ord('q'), 27]:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
