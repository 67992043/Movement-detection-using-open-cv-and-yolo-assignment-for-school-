import argparse
import math
from collections import defaultdict
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Movement detection and object tracking using Ultralytics YOLO."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g., 0) or path to a video file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="YOLO model weights (e.g., yolo26n.pt or yolo11n.pt).",
    )
    parser.add_argument(
        "--move-threshold",
        type=float,
        default=15.0,
        help="Minimum center displacement (in pixels) between frames to classify an object as moving.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Confidence threshold for YOLO detections.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional path to save the annotated output video (e.g., output_yolo.mp4).",
    )
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {args.source}")

    # Load YOLO model (automatically downloads weights if not present locally)
    model = YOLO(args.model)

    # Store previous center coordinates for each tracked object ID
    prev_centers = {}
    track_history = defaultdict(list)

    writer = None
    if args.output:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO with ByteTrack persistence so each object gets a consistent ID
        results = model.track(
            frame, persist=True, tracker="bytetrack.yaml", conf=args.conf, verbose=False
        )

        any_moving = False

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            class_ids = results[0].boxes.cls.int().cpu().tolist()
            names = results[0].names

            for box, track_id, cls_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                label_name = names[cls_id]

                # Calculate displacement from the previous frame
                displacement = 0.0
                if track_id in prev_centers:
                    px, py = prev_centers[track_id]
                    displacement = math.hypot(cx - px, cy - py)

                prev_centers[track_id] = (cx, cy)

                # Keep short trail of recent positions
                track_history[track_id].append((int(cx), int(cy)))
                if len(track_history[track_id]) > 20:
                    track_history[track_id].pop(0)

                is_moving = displacement >= args.move_threshold
                if is_moving:
                    any_moving = True
                    color = (0, 0, 255)  # Red for moving objects
                    state = "MOVING"
                else:
                    color = (255, 180, 0)  # Blue/Cyan for stationary objects
                    state = "STATIONARY"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                caption = f"ID:{track_id} {label_name} [{state}] ({displacement:.1f}px)"
                cv2.putText(
                    frame,
                    caption,
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

                # Draw motion trail
                points = track_history[track_id]
                for i in range(1, len(points)):
                    cv2.line(frame, points[i - 1], points[i], color, 2)

        banner = "YOLO STATUS: MOVEMENT DETECTED" if any_moving else "YOLO STATUS: NO MOVEMENT"
        banner_color = (0, 0, 255) if any_moving else (0, 255, 0)
        cv2.putText(
            frame,
            banner,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            banner_color,
            2,
        )

        if writer is not None:
            writer.write(frame)

        cv2.imshow("YOLO Movement Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
