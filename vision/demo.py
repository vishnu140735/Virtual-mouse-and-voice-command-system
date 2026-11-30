"""Phase 1 Standalone Demo (M1-M4): Hand Gesture Virtual Mouse."""

import time

import cv2
import pyautogui

from vision.activation_control import ActivationController, ControlAction
from vision.capture import VideoCaptureModule
from vision.gesture_classifier import AdaptiveGestureClassifier
from vision.landmarks import HandLandmarkExtractor


def execute_os_action(action: ControlAction, was_dragging: bool) -> bool:
    """Execute validated cursor/click/drag actions via PyAutoGUI. Returns new dragging state."""
    if action.screen_xy is not None:
        pyautogui.moveTo(action.screen_xy[0], action.screen_xy[1], _pause=False)

    if action.dragging and not was_dragging:
        pyautogui.mouseDown(_pause=False)
    elif not action.dragging and was_dragging:
        pyautogui.mouseUp(_pause=False)

    if action.trigger_left_click:
        pyautogui.click(_pause=False)
    if action.trigger_right_click:
        pyautogui.rightClick(_pause=False)
    if action.trigger_scroll_up:
        pyautogui.scroll(3, _pause=False)
    if action.trigger_scroll_down:
        pyautogui.scroll(-3, _pause=False)
    if action.trigger_volume_up:
        pyautogui.press("volumeup", _pause=False)
    if action.trigger_volume_down:
        pyautogui.press("volumedown", _pause=False)

    return action.dragging


def run_demo(camera_index: int = 0) -> None:
    """Run the Phase 1 webcam gesture control loop."""
    pyautogui.FAILSAFE = True
    screen_w, screen_h = pyautogui.size()

    capture = VideoCaptureModule(camera_index=camera_index)
    if not capture.start():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    extractor = HandLandmarkExtractor()
    classifier = AdaptiveGestureClassifier()
    controller = ActivationController(screen_width=screen_w, screen_height=screen_h)

    was_dragging = False
    prev_time = time.monotonic()

    try:
        while True:
            frame = capture.read_frame()
            if frame is None:
                continue

            landmarks = extractor.extract(frame.rgb)
            display = frame.bgr.copy()

            if landmarks is not None:
                extractor.draw_landmarks(display, landmarks)
                prediction = classifier.predict(landmarks, brightness=frame.brightness)
                action = controller.process(prediction)
                was_dragging = execute_os_action(action, was_dragging)

                status = "ACTIVE" if action.active else "INACTIVE (Hold Open Palm)"
                color = (0, 220, 0) if action.active else (0, 140, 255)
                cv2.putText(
                    display,
                    f"State: {status} | Gesture: {prediction.gesture.value}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )
                if 0.0 < action.hold_progress < 1.0 and landmarks.pixels:
                    cv2.ellipse(
                        display,
                        landmarks.pixels[0],
                        (28, 28),
                        -90,
                        0,
                        int(360 * action.hold_progress),
                        color,
                        4,
                    )
            else:
                if was_dragging:
                    pyautogui.mouseUp(_pause=False)
                    was_dragging = False
                cv2.putText(
                    display,
                    "No hand detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                )

            now = time.monotonic()
            fps = 1.0 / max(now - prev_time, 1e-4)
            prev_time = now
            cv2.putText(
                display,
                f"FPS: {fps:.1f} | Brightness: {frame.brightness:.0f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow("Virtual Mouse - Phase 1 Demo (Press Q or ESC to quit)", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        if was_dragging:
            pyautogui.mouseUp(_pause=False)
        extractor.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_demo()
