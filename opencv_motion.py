import argparse
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Movement detection using OpenCV Background Subtraction (MOG2)."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g., 0) or path to a video file.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=1200,
        help="Minimum contour area in pixels to trigger movement detection.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional path to save the annotated output video (e.g., output_opencv.mp4).",
    )
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {args.source}")

    # Initialize MOG2 background subtractor (detectShadows=True marks shadows in gray: 127)
    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=25, detectShadows=True
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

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

        # 1. Apply background subtraction
        fg_mask = back_sub.apply(frame)

        # 2. Threshold out shadows (keep only strong foreground pixels > 200)
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # 3. Clean up noise using morphological opening and dilation
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.dilate(thresh, kernel, iterations=2)

        # 4. Find contours of moving regions
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        motion_detected = False
        for contour in contours:
            if cv2.contourArea(contour) < args.min_area:
                continue

            motion_detected = True
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                "Motion",
                (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        status_text = "STATUS: MOVEMENT DETECTED" if motion_detected else "STATUS: STATIC"
        status_color = (0, 0, 255) if motion_detected else (0, 255, 0)
        cv2.putText(
            frame,
            status_text,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2,
        )

        if writer is not None:
            writer.write(frame)

        cv2.imshow("OpenCV Movement Detection", frame)
        cv2.imshow("Foreground Mask", thresh)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
