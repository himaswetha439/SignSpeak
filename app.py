import cv2
import mediapipe as mp
import pyttsx3
import streamlit as st
import numpy as np


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SignSpeak",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 SignSpeak - Sign Language to Speech")
st.caption("Real-time Hand Gesture Recognition with Text and Voice")


# =====================================================
# 2. GESTURE MESSAGES
# =====================================================

GESTURES = {
    "OPEN_HAND": "Hello",
    "FIST": "Yes",
    "THUMBS_UP": "Good",
    "THUMBS_DOWN": "No",
    "PEACE": "Thank you",
    "POINT": "You"
}


# =====================================================
# 3. TEXT TO SPEECH
# =====================================================

def speak(text):

    engine = None

    try:

        # Create a fresh speech engine for every word

        engine = pyttsx3.init()

        engine.setProperty("rate", 150)

        engine.setProperty("volume", 1.0)

        # Speak recognized text

        engine.say(text)

        engine.runAndWait()

        return True

    except Exception as e:

        st.error(f"Speech Error: {e}")

        return False

    finally:

        if engine is not None:

            try:
                engine.stop()

            except:
                pass


# =====================================================
# 4. DISTANCE FUNCTION
# =====================================================

def distance(p1, p2):

    return np.linalg.norm(
        np.array(p1) - np.array(p2)
    )


# =====================================================
# 5. GESTURE CLASSIFICATION
# =====================================================

def classify_landmarks(lm, frame_shape):

    height, width = frame_shape[:2]

    aspect = width / height

    # Convert landmark coordinates

    def point(i):

        return np.array([
            lm[i].x * aspect,
            lm[i].y
        ])

    wrist = point(0)

    # Palm direction

    palm_axis = point(9) - wrist

    palm_length = np.linalg.norm(palm_axis)

    if palm_length < 0.001:

        return None

    palm_axis = palm_axis / palm_length

    # ---------------------------------------------
    # FINGER DETECTION
    # ---------------------------------------------

    fingers = [
        (8, 6),     # Index
        (12, 10),   # Middle
        (16, 14),   # Ring
        (20, 18)    # Pinky
    ]

    finger_states = []

    for tip, joint in fingers:

        tip_distance = distance(
            point(tip), wrist
        )

        joint_distance = distance(
            point(joint), wrist
        )

        finger_up = (
            tip_distance > joint_distance * 1.12
        )

        finger_states.append(finger_up)

    finger_count = sum(finger_states)

    # ---------------------------------------------
    # THUMB DETECTION
    # ---------------------------------------------

    thumb_base = point(2)

    thumb_tip = point(4)

    thumb_vector = thumb_tip - thumb_base

    thumb_projection = (
        np.dot(thumb_vector, palm_axis) / palm_length
    )

    thumb_length = (
        np.linalg.norm(thumb_vector) / palm_length
    )

    # ---------------------------------------------
    # THUMBS UP
    # ---------------------------------------------

    if (
        finger_count == 0
        and thumb_projection > 0.18
        and thumb_length > 0.15
    ):

        return "THUMBS_UP"

    # ---------------------------------------------
    # THUMBS DOWN
    # ---------------------------------------------

    if (
        finger_count == 0
        and thumb_projection < -0.18
        and thumb_length > 0.15
    ):

        return "THUMBS_DOWN"

    # ---------------------------------------------
    # FIST
    # ---------------------------------------------

    if finger_count == 0:

        return "FIST"

    # ---------------------------------------------
    # OPEN HAND
    # ---------------------------------------------

    if finger_count == 4:

        return "OPEN_HAND"

    # ---------------------------------------------
    # PEACE
    # ---------------------------------------------

    if (
        finger_states[0]
        and finger_states[1]
        and not finger_states[2]
        and not finger_states[3]
    ):

        return "PEACE"

    # ---------------------------------------------
    # POINT
    # ---------------------------------------------

    if (
        finger_states[0]
        and not finger_states[1]
        and not finger_states[2]
        and not finger_states[3]
    ):

        return "POINT"

    return None


# =====================================================
# 6. MEDIAPIPE INITIALIZATION
# =====================================================

mp_hands = mp.solutions.hands

mp_draw = mp.solutions.drawing_utils


# =====================================================
# 7. SIDEBAR CONTROLS
# =====================================================

st.sidebar.title("⚙️ Settings")

start_camera = st.sidebar.checkbox(
    "Start Webcam",
    value=False
)

enable_speech = st.sidebar.checkbox(
    "Enable Speech",
    value=True
)

st.sidebar.markdown("---")

st.sidebar.subheader("Supported Gestures")

for gesture, word in GESTURES.items():

    st.sidebar.write(
        f"{gesture} → {word}"
    )


# =====================================================
# 8. MAIN UI
# =====================================================

frame_placeholder = st.empty()

status_placeholder = st.empty()

text_placeholder = st.empty()


# =====================================================
# 9. CAMERA PROCESSING
# =====================================================

if start_camera:

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        st.error("Camera not detected! Check permissions.")

    else:

        # -----------------------------------------
        # STABILITY VARIABLES
        # -----------------------------------------

        candidate_gesture = None

        candidate_frames = 0

        stable_gesture = None

        last_spoken = None

        no_gesture_frames = 0

        REQUIRED_FRAMES = 6

        RESET_FRAMES = 8

        # -----------------------------------------
        # MEDIAPIPE HAND DETECTION
        # -----------------------------------------

        with mp_hands.Hands(

            static_image_mode=False,

            max_num_hands=1,

            min_detection_confidence=0.65,

            min_tracking_confidence=0.65

        ) as hands:

            try:

                while cap.isOpened():

                    success, frame = cap.read()

                    if not success:

                        st.error("Unable to read camera frame.")

                        break

                    # ---------------------------------
                    # MIRROR CAMERA
                    # ---------------------------------

                    frame = cv2.flip(frame, 1)

                    # ---------------------------------
                    # CONVERT BGR TO RGB
                    # ---------------------------------

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    # ---------------------------------
                    # MEDIAPIPE PROCESSING
                    # ---------------------------------

                    results = hands.process(rgb)

                    detected_gesture = None

                    if results.multi_hand_landmarks:

                        hand = results.multi_hand_landmarks[0]

                        # Draw hand landmarks

                        mp_draw.draw_landmarks(
                            frame,
                            hand,
                            mp_hands.HAND_CONNECTIONS
                        )

                        # Recognize gesture

                        detected_gesture = classify_landmarks(
                            hand.landmark,
                            frame.shape
                        )

                    # =================================
                    # GESTURE STABILIZATION
                    # =================================

                    if detected_gesture:

                        no_gesture_frames = 0

                        if detected_gesture == candidate_gesture:

                            candidate_frames += 1

                        else:

                            candidate_gesture = detected_gesture

                            candidate_frames = 1

                        # Confirm stable gesture

                        if candidate_frames >= REQUIRED_FRAMES:

                            stable_gesture = candidate_gesture

                    else:

                        candidate_gesture = None

                        candidate_frames = 0

                        no_gesture_frames += 1

                        # Reset after removing hand

                        if no_gesture_frames >= RESET_FRAMES:

                            stable_gesture = None

                            last_spoken = None

                    # =================================
                    # DISPLAY RECOGNIZED GESTURE
                    # =================================

                    if stable_gesture:

                        word = GESTURES[stable_gesture]

                        # Draw output background

                        cv2.rectangle(
                            frame,
                            (10, 10),
                            (550, 110),
                            (0, 0, 0),
                            -1
                        )

                        # Display gesture

                        cv2.putText(
                            frame,
                            f"Gesture: {stable_gesture}",
                            (25, 45),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2
                        )

                        # Display meaning

                        cv2.putText(
                            frame,
                            f"Meaning: {word}",
                            (25, 85),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 255),
                            2
                        )

                        status_placeholder.success(
                            f"Detected Gesture: {stable_gesture}"
                        )

                        text_placeholder.markdown(
                            f"## 📝 Recognized Text: {word}"
                        )

                        # =================================
                        # TEXT TO SPEECH
                        # =================================

                        if stable_gesture != last_spoken:

                            if enable_speech:

                                speak(word)

                            # Prevent repeated speech

                            last_spoken = stable_gesture

                    else:

                        cv2.putText(
                            frame,
                            "Show a hand gesture",
                            (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 255),
                            2
                        )

                        status_placeholder.info(
                            "Waiting for a hand gesture..."
                        )

                    # =================================
                    # DISPLAY CAMERA
                    # =================================

                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    frame_placeholder.image(
                        frame_rgb,
                        channels="RGB"
                    )

                    # =================================
                    # STOP CAMERA
                    # =================================

                    cv2.imshow(
                        "SignSpeak Camera - Press Q to Stop",
                        frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord('q'):

                        break

            finally:

                cap.release()

                cv2.destroyAllWindows()


# =====================================================
# 10. INITIAL SCREEN
# =====================================================

else:

    st.info(
        "👈 Enable Start Webcam from the sidebar."
    )

    st.markdown("""
    ### 🤟 Supported Gestures

    | Gesture | Recognized Text | Voice Output |
    |---|---|---|
    | 🖐️ Open Hand | Hello | Hello |
    | ✊ Closed Fist | Yes | Yes |
    | 👍 Thumbs Up | Good | Good |
    | 👎 Thumbs Down | No | No |
    | ✌️ Peace | Thank you | Thank you |
    | ☝️ Point | You | You |

    ### How it works

    1. Enable the webcam.
    2. Show a hand gesture.
    3. The system recognizes the gesture.
    4. Recognized text appears on the screen.
    5. The system speaks the recognized word.
    """)
    