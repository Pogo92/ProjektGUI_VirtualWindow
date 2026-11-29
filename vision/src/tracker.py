import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from src.filters import AdaptiveEMAFilter3D


class HeadTracker:
    def __init__(self, model_path="face_landmarker.task", focal_scale=0.65):
        if not os.path.exists(model_path):
            print("Pobieranie modelu FaceLandmarker...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, model_path)
            print("Model pobrany pomyślnie.")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=4,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.timestamp_ms = 0

        self.focal_scale = focal_scale
        self.PNP_INDICES = [168, 1, 33, 263, 61, 291]
        self.LEFT_IRIS_IDX = 468
        self.RIGHT_IRIS_IDX = 473

        self.model_points_3d = np.array([
            (0.0,    0.0,    0.0),
            (0.0,   -0.035,  0.028),
            (-0.042, -0.005, -0.015),
            (0.042,  -0.005, -0.015),
            (-0.024, -0.072,  0.005),
            (0.024,  -0.072,  0.005),
        ], dtype=np.float64)

        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Stabilny filtr adaptacyjny EMA (zero przestrzeliwania Z przy 15 FPS)
        self.filter_3d = AdaptiveEMAFilter3D(min_alpha=0.18, max_alpha=0.75, speed_threshold=0.04)

        self.offset_x = 0.0
        self.offset_y = 0.0
        self.raw_uncalibrated_z = 0.6

        self.locked_anchor_2d = None
        self.last_valid_coords = None
        self.last_seen_time = 0.0
        self.HOLD_TIMEOUT = 0.45
        self.MAX_JUMP_DIST = 0.22

        self.show_filtered_viz = True

    def toggle_viz_mode(self):
        self.show_filtered_viz = not self.show_filtered_viz
        mode_name = "FILTERED" if self.show_filtered_viz else "RAW"
        print(f"Tryb wizualizacji: {mode_name}")

    def calibrate(self, target_distance=0.60):
        if self.last_valid_coords is None:
            print("Kalibracja nieudana: brak wykrytej twarzy.")
            return False

        if self.raw_uncalibrated_z > 0:
            self.focal_scale = target_distance / self.raw_uncalibrated_z

        self.offset_x += self.last_valid_coords[0]
        self.offset_y += self.last_valid_coords[1]

        self.filter_3d.reset()
        print(f"Skalibrowano! focal_scale={self.focal_scale:.3f}, offset=({self.offset_x:.3f}, {self.offset_y:.3f})")
        return True

    def _estimate_pose_for_face(self, landmarks, w, h, camera_matrix):
        image_points_2d = np.array([
            (landmarks[idx].x * w, landmarks[idx].y * h)
            for idx in self.PNP_INDICES
        ], dtype=np.float64)

        # SOLVEPNP_SQPNP eliminuje odbicia lustrzane i eksplozje osi przy skrajnym obrocie głowy
        success, rvec, tvec = cv2.solvePnP(
            self.model_points_3d,
            image_points_2d,
            camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_SQPNP
        )
        if not success:
            return None, None, None, None

        pos_x = float(tvec[0][0])
        pos_y = float(-tvec[1][0])
        pos_z = float(tvec[2][0])

        # Odrzucamy fizycznie niemożliwe odczyty (< 15 cm lub za kamerą)
        if pos_z < 0.15 or pos_z > 4.0:
            return None, None, None, None

        return (pos_x, pos_y, pos_z), rvec, tvec, image_points_2d

    def _draw_visualization(self, frame, active_landmarks, raw_coords, filtered_coords,
                            rvec, tvec, image_points_2d, camera_matrix, w, h):
        axis_3d = np.float32([[0.05, 0, 0], [0, 0.05, 0], [0, 0, 0.05]])

        if self.show_filtered_viz:
            for pt in image_points_2d:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (0, 200, 0), -1)

            filt_tvec = np.array([
                [filtered_coords[0] + self.offset_x],
                [-(filtered_coords[1] + self.offset_y)],
                [filtered_coords[2]]
            ], dtype=np.float64)

            origin_pt, _ = cv2.projectPoints(
                np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
                np.zeros((3, 1)), filt_tvec, camera_matrix, self.dist_coeffs
            )
            origin = (int(origin_pt[0][0][0]), int(origin_pt[0][0][1]))

            cv2.circle(frame, origin, 7, (0, 255, 255), -1)
            cv2.circle(frame, origin, 11, (0, 255, 0), 2)

            raw_origin = (int(image_points_2d[0][0]), int(image_points_2d[0][1]))
            img_pts, _ = cv2.projectPoints(axis_3d, rvec, tvec, camera_matrix, self.dist_coeffs)
            cv2.line(frame, raw_origin, (int(img_pts[0][0][0]), int(img_pts[0][0][1])), (0, 0, 255), 2)
            cv2.line(frame, raw_origin, (int(img_pts[1][0][0]), int(img_pts[1][0][1])), (0, 255, 0), 2)
            cv2.line(frame, raw_origin, (int(img_pts[2][0][0]), int(img_pts[2][0][1])), (255, 0, 0), 2)

            cv2.putText(frame, "VIZ: FILTERED [F]", (w - 220, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        else:
            for pt in image_points_2d:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (0, 0, 255), -1)

            if len(active_landmarks) > self.RIGHT_IRIS_IDX:
                l_iris = active_landmarks[self.LEFT_IRIS_IDX]
                r_iris = active_landmarks[self.RIGHT_IRIS_IDX]
                cv2.circle(frame, (int(l_iris.x * w), int(l_iris.y * h)), 3, (255, 100, 0), -1)
                cv2.circle(frame, (int(r_iris.x * w), int(r_iris.y * h)), 3, (255, 100, 0), -1)

            origin = (int(image_points_2d[0][0]), int(image_points_2d[0][1]))
            img_pts, _ = cv2.projectPoints(axis_3d, rvec, tvec, camera_matrix, self.dist_coeffs)
            cv2.line(frame, origin, (int(img_pts[0][0][0]), int(img_pts[0][0][1])), (0, 0, 255), 2)
            cv2.line(frame, origin, (int(img_pts[1][0][0]), int(img_pts[1][0][1])), (0, 255, 0), 2)
            cv2.line(frame, origin, (int(img_pts[2][0][0]), int(img_pts[2][0][1])), (255, 0, 0), 2)

            cv2.putText(frame, "VIZ: RAW [F]", (w - 220, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        raw_text = f"RAW: X:{raw_coords[0]:+.3f} Y:{raw_coords[1]:+.3f} Z:{raw_coords[2]:.3f}"
        cv2.putText(frame, raw_text, (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        self.timestamp_ms += 33
        detection_result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)

        h, w, _ = frame.shape
        now = time.time()

        focal_length = float(w) * self.focal_scale
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        faces = detection_result.face_landmarks if detection_result.face_landmarks else []
        selected_idx = None

        if faces:
            anchors = [np.array([f[168].x, f[168].y]) for f in faces]

            if self.locked_anchor_2d is not None:
                distances = [np.linalg.norm(a - self.locked_anchor_2d) for a in anchors]
                min_dist = min(distances)
                best_idx = int(np.argmin(distances))

                if min_dist < self.MAX_JUMP_DIST:
                    selected_idx = best_idx
                elif (now - self.last_seen_time) > self.HOLD_TIMEOUT:
                    selected_idx = best_idx
                    self.filter_3d.reset()
            else:
                screen_center = np.array([0.5, 0.5])
                distances_to_center = [np.linalg.norm(a - screen_center) for a in anchors]
                selected_idx = int(np.argmin(distances_to_center))
                self.filter_3d.reset()

        for idx, landmarks in enumerate(faces):
            if idx != selected_idx:
                ix, iy = int(landmarks[168].x * w), int(landmarks[168].y * h)
                cv2.circle(frame, (ix, iy), 8, (150, 150, 150), 2)
                cv2.putText(frame, "IGNORED", (ix - 30, iy - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

        if selected_idx is not None:
            active_landmarks = faces[selected_idx]
            raw_coords, rvec, tvec, image_points_2d = self._estimate_pose_for_face(
                active_landmarks, w, h, camera_matrix
            )

            if raw_coords is not None:
                self.locked_anchor_2d = np.array([active_landmarks[168].x, active_landmarks[168].y])
                self.last_seen_time = now
                self.raw_uncalibrated_z = raw_coords[2] / self.focal_scale

                calibrated_raw = (
                    raw_coords[0] - self.offset_x,
                    raw_coords[1] - self.offset_y,
                    raw_coords[2]
                )
                filtered_coords = self.filter_3d.update(calibrated_raw)
                self.last_valid_coords = filtered_coords

                self._draw_visualization(
                    frame, active_landmarks, calibrated_raw, filtered_coords,
                    rvec, tvec, image_points_2d, camera_matrix, w, h
                )

                return filtered_coords, frame

        if self.last_valid_coords is not None and (now - self.last_seen_time) <= self.HOLD_TIMEOUT:
            cv2.putText(frame, "HOLD (podtrzymanie pozycji)", (20, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            return self.last_valid_coords, frame

        self.locked_anchor_2d = None
        self.last_valid_coords = None
        return None, frame

    def close(self):
        self.landmarker.close()