    import tflite_runtime.interpreter as tflite
    import cv2
    import numpy as np
    import time

    # =========================================================
    # CONFIG
    # =========================================================

    MODEL_PATH = "/home/raspberry/new2_garbage_model_int8_v3.tflite"

    CLASS_LABELS  = ['biological', 'can', 'cardboard', 'paper', 'plastic']
    RIGHT_CLASSES = ['paper', 'cardboard', 'plastic', 'can']
    LEFT_CLASSES  = ['biological']

    # ROI
    ROI_TOP_LEFT     = (89, 21)
    ROI_BOTTOM_RIGHT = (486, 384)

    # Background subtractor
    BG_HISTORY       = 200
    BG_VAR_THRESHOLD = 60   
    BG_WARMUP_FRAMES = 60

    MIN_BLOB_AREA    = 6000  # px²
    MIN_BLOB_W       = 60    # px
    MIN_BLOB_H       = 60    # px
    MAX_ASPECT_RATIO = 4.0
    MIN_ASPECT_RATIO = 0.25
    MIN_SOLIDITY     = 0.45  # area/convex_hull_area
    MIN_FILL_RATIO   = 0.20  # area/bounding_box_area

    # Morph
    MORPH_KSIZE = (10, 10)  

    # Stability
    STABLE_FRAMES    = 12
    MAX_CENTER_SHIFT = 25    # px
    MAX_AREA_CHANGE  = 0.35  # fraction

    # Post-classification
    RESULT_HOLD_SEC  = 2.0

    # =========================================================
    # LOAD MODEL
    # =========================================================

    interpreter = tflite.Interpreter(
        model_path=MODEL_PATH,
        num_threads=4
    )
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    output_scale, output_zero_point = output_details[0]['quantization']

    print("✅ Model Loaded")

    # =========================================================
    # GLOBALS
    # =========================================================

    bg_subtractor  = None
    morph_kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KSIZE)
    prev_gray_roi  = None   # for frame-diff assist (non-blocking)

    x1, y1 = ROI_TOP_LEFT
    x2, y2 = ROI_BOTTOM_RIGHT

    # =========================================================
    # CAMERA
    # =========================================================


    def init_camera():
        print("🔍 Searching camera...")

        # Try V4L2 devices first
        for dev in ["/dev/video0", "/dev/video1", "/dev/video2"]:
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            if cap.isOpened():
                print(f"✅ Camera found: {dev}")
                return cap
            cap.release()

        # Fallback: index mode
        for index in range(3):
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                print(f"✅ Camera found at index {index}")
                return cap
            cap.release()

        print("❌ No camera found")
        exit()

    # initialize camera properly
    cap = init_camera()

    # apply settings ONLY AFTER valid camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 10)

    print("✅ Camera Ready")



    # =========================================================
    # BACKGROUND RESET
    # =========================================================

    def reset_background(cap, frames=BG_WARMUP_FRAMES):
        global bg_subtractor, prev_gray_roi

        print(f"\n🔄 Learning background ({frames} frames — keep plate empty)…")

        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=BG_HISTORY,
            varThreshold=BG_VAR_THRESHOLD,
            detectShadows=True
        )

       
        prev_gray_roi = None

        for i in range(frames):
            ret, frame = cap.read()
            if not ret:
                continue

            roi  = frame[y1:y2, x1:x2]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)

            bg_subtractor.apply(blur, learningRate=0.05)

            if i % 30 == 0:
                print(f"  … {i}/{frames}")

        print("✅ Background learned\n")

    # =========================================================
    # BLOB VALIDATION
    # =========================================================

    def is_valid_blob(contour):
        """
        Returns True only if contour passes all geometry filters.
        These replace the broken vote/diff-gate approach.
        """
        area = cv2.contourArea(contour)
        if area < MIN_BLOB_AREA:
            return False                         

        x, y, w, h = cv2.boundingRect(contour)

        if w < MIN_BLOB_W or h < MIN_BLOB_H:
            return False                        

        aspect = w / float(h) if h > 0 else 999
        if aspect > MAX_ASPECT_RATIO or aspect < MIN_ASPECT_RATIO:
            return False                            

        hull      = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return False
        if (area / hull_area) < MIN_SOLIDITY:
            return False                            
        if (area / (w * h)) < MIN_FILL_RATIO:
            return False

        return True

    # =========================================================
    # DETECT OBJECT
    # =========================================================

    def detect_object(roi):
        global prev_gray_roi

        # Preprocess
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # MOG2
        fg_raw  = bg_subtractor.apply(blur, learningRate=0)
        fg_mask = np.where(fg_raw == 255, 255, 0).astype(np.uint8)  # drop shadows

        # Morphology cleanup
        fg_mask = cv2.medianBlur(fg_mask, 5)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  morph_kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, morph_kernel)

 
        if prev_gray_roi is not None:
            diff = cv2.absdiff(blur, prev_gray_roi)
            _, diff_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_DILATE, morph_kernel)
            fg_mask = cv2.bitwise_or(fg_mask, diff_mask) 

        prev_gray_roi = blur.copy()

        # Contours
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        valid = [c for c in contours if is_valid_blob(c)]

        if not valid:
            return False, fg_mask, None, 0, None

        largest = max(valid, key=cv2.contourArea)
        area    = cv2.contourArea(largest)
        x, y, w, h = cv2.boundingRect(largest)
        center  = (int(x + w / 2), int(y + h / 2))

        return True, fg_mask, largest, area, center

    # =========================================================
    # EXTRACT CROP
    # =========================================================

    def extract_object(roi, contour):
        x, y, w, h = cv2.boundingRect(contour)
        pad = 20
        cx1 = max(0, x - pad)
        cy1 = max(0, y - pad)
        cx2 = min(roi.shape[1], x + w + pad)
        cy2 = min(roi.shape[0], y + h + pad)
        return roi[cy1:cy2, cx1:cx2]

    # =========================================================
    # CLASSIFY
    # =========================================================

    def predict_frame(frame):
        img      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w     = img.shape[:2]
        scale    = 224 / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized  = cv2.resize(img, (new_w, new_h))
        padded   = np.zeros((224, 224, 3), dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        inp      = np.expand_dims(padded, axis=0)

        interpreter.set_tensor(input_details[0]['index'], inp)
        interpreter.invoke()

        out  = interpreter.get_tensor(output_details[0]['index'])
        flt  = (out.astype(np.float32) - output_zero_point) * output_scale
        idx  = int(np.argmax(flt))
        conf = float(flt[0][idx]) * 100

        return CLASS_LABELS[idx], conf, flt[0]

    # =========================================================
    # DRAW UI
    # =========================================================

    def draw_overlay(frame, state, label, confidence, stable_count, area):
        h, w = frame.shape[:2]

        STATE_COLORS = {
            "WAITING":  (120, 120, 120),
            "MOTION":   (0,  165, 255),
            "STABLE":   (0,  255, 255),
            "RESULT":   (0,  255,   0),
            "COOLDOWN": (0,  200, 100),
        }
        color = STATE_COLORS.get(state, (255, 255, 255))

        cv2.rectangle(frame, ROI_TOP_LEFT, ROI_BOTTOM_RIGHT, color, 3)
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)

        text = {
            "WAITING":  "PLACE ITEM",
            "MOTION":   f"HOLD STILL  [{stable_count}/{STABLE_FRAMES}]",
            "STABLE":   "ANALYSING...",
            "RESULT":   f"{label.upper()}  {confidence:.1f}%",
            "COOLDOWN": "REMOVE ITEM",
        }.get(state, state)

        cv2.putText(frame, text, (20, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # Stability progress bar
        if state == "MOTION":
            prog = int((stable_count / STABLE_FRAMES) * (w - 40))
            cv2.rectangle(frame, (20, 65), (w - 20, 75), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, 65), (20 + prog, 75), color, -1)

        # Debug info bottom
        cv2.putText(frame, f"Blob:{int(area)}  State:{state}",
                    (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (160, 160, 160), 1)

        return frame

    # =========================================================
    # STATE MACHINE
    # =========================================================

    state                = "WAITING"
    stable_count         = 0
    last_prediction_time = 0.0
    label                = ""
    confidence           = 0.0
    all_scores           = None
    prev_center          = None
    prev_area_sm         = None

    # =========================================================
    # WARMUP
    # =========================================================

    reset_background(cap, frames=BG_WARMUP_FRAMES)

    # =========================================================
    # MAIN LOOP
    # =========================================================

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()
        roi = frame[y1:y2, x1:x2]

        object_present, fg_mask, contour, area, center = detect_object(roi)

        # --------------------------------------------------
        # STATE MACHINE
        # --------------------------------------------------

        if state == "WAITING":
            stable_count = 0
            prev_center  = None
            prev_area_sm = None

            if object_present:
                state = "MOTION"
                print("📦 Object detected")

        # ------------------------------------------------
        elif state == "MOTION":
            if object_present:
                stable = True

                if prev_center is not None:
                    dx = abs(center[0] - prev_center[0])
                    dy = abs(center[1] - prev_center[1])
                    if dx > MAX_CENTER_SHIFT or dy > MAX_CENTER_SHIFT:
                        stable = False

                if prev_area_sm is not None and prev_area_sm > 0:
                    if abs(area - prev_area_sm) / prev_area_sm > MAX_AREA_CHANGE:
                        stable = False

                stable_count = (stable_count + 1) if stable \
                            else max(0, stable_count - 2)

                prev_center  = center
                prev_area_sm = area

                if stable_count >= STABLE_FRAMES:
                    state = "STABLE"

            else:
                stable_count = 0
                state = "WAITING"

        # ------------------------------------------------
        elif state == "STABLE":
            print("⏳ Classifying...")

            cropped = extract_object(roi, contour)
            cv2.imshow("Detected Object", cropped)

            label, confidence, all_scores = predict_frame(cropped)

            direction = "RIGHT" if label in RIGHT_CLASSES else \
                        "LEFT"  if label in LEFT_CLASSES  else "UNKNOWN"

            print(f"🏆 {label.upper()} {confidence:.1f}%  ➡️  {direction}")

            state = "RESULT"
            last_prediction_time = now

        # ------------------------------------------------
        elif state == "RESULT":
            if now - last_prediction_time > RESULT_HOLD_SEC:
                state = "COOLDOWN"

        # ------------------------------------------------
        elif state == "COOLDOWN":
            if not object_present:
                print("\n✅ Ready\n")
                state        = "WAITING"
                stable_count = 0

        # --------------------------------------------------
        # DRAW
        # --------------------------------------------------

        display = draw_overlay(
            frame.copy(), state, label, confidence, stable_count, area
        )

        if contour is not None:
            shifted = contour.copy()
            shifted[:, :, 0] += x1
            shifted[:, :, 1] += y1
            cv2.drawContours(display, [shifted], -1, (0, 255, 0), 2)

        cv2.imshow("Smart Trash Classifier", display)
        cv2.imshow("Foreground Mask",        fg_mask)

        # --------------------------------------------------
        # KEYS
        # --------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('r'):
            state        = "WAITING"
            stable_count = 0
            reset_background(cap, frames=BG_WARMUP_FRAMES)

        elif key == ord('+'):
            MIN_BLOB_AREA += 500
            print(f"🔧 MIN_BLOB_AREA → {MIN_BLOB_AREA}")

        elif key == ord('-'):
            MIN_BLOB_AREA = max(1000, MIN_BLOB_AREA - 500)
            print(f"🔧 MIN_BLOB_AREA → {MIN_BLOB_AREA}")

        elif key == ord('d'):
            print(f"""
    ── Debug ───────────────────────────────
    State:        {state}
    Stable count: {stable_count}/{STABLE_FRAMES}
    Object:       {object_present}
    Blob area:    {int(area)}
    MIN_BLOB_AREA {MIN_BLOB_AREA}
    MIN_SOLIDITY  {MIN_SOLIDITY}
    ────────────────────────────────────────""")

    # =========================================================
    # CLEANUP
    # =========================================================

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Done")