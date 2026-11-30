import time
import cv2
from src.tracker import HeadTracker
from src.sender import UDPSender


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Błąd: Nie można otworzyć kamery.")
        return

    tracker = HeadTracker(focal_scale=0.65)
    sender = UDPSender(host="127.0.0.1", port=5052)

    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Błąd: Nie udało się pobrać klatki z kamery.")
                break

            # Odbicie lustrzane obrazu
            frame = cv2.flip(frame, 1)

            # Detekcja pozycji 3D
            coords, frame = tracker.process_frame(frame)

            # Wysłanie danych po UDP do Unity
            sender.send(coords)

            # Obliczanie FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
            prev_time = curr_time

            # Wyświetlanie statusu na ekranie
            cv2.putText(frame, f"FPS: {int(fps)} | UDP: 127.0.0.1:5052", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if coords is not None:
                x, y, z = coords
                cv2.putText(frame, f"X: {x:+.2f} m | Y: {y:+.2f} m | Z: {z:.2f} m",
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            else:
                cv2.putText(frame, "BRAK DETEKCJI (wysylam pozycje domyslna)",
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(frame, "[C] Kalibracja 60cm | [F] Filtr/RAW | [R] Reset twarzy | [Q] Wyjscie",
                        (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("Wirtualne Okno - Head Tracking", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('f'):
                tracker.toggle_viz_mode()
            elif key == ord('c'):
                tracker.calibrate(target_distance=0.60)
            elif key == ord('r'):
                tracker.locked_anchor_2d = None
                tracker.filter_3d.reset()
    finally:
        sender.close()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()