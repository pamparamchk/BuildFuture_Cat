import cv2
import numpy as np
import time
import math
import random
import os
import qrcode

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
except ImportError:
    raise ImportError("Please run: pip install opencv-python mediapipe qrcode pillow")

CAT_SPRITE_DICT = {
    "IDLE_DOT": 0,
    "IDLE_TRIANGLE": 1,

    "SLEEP_1Z": 4,
    "SLEEP_2Z": 5,
    "SLEEP_3Z": 6,

    "ALARM": 7,
    "SIGH_1": 8,
    "SIGH_2": 9,

    "HEART_0": 10,
    "HEART_1": 11,
    "HEART_2": 12,
    "HEART_3": 13,
    "HEART_4": 14,
    "HEART_5": 15,
    "HEART_6": 16,
    "HEART_7": 17,
    "HEART_8": 18,
    "HEART_9": 19,

    "IDLE": 0,
    "JUMP": 7,
    "PARACHUTE": 3,
    "GRABBED": 2
}

FOOD_SPRITE_DICT = {
    "CAN_CLOSED": 0,
    "CAN_OPENING_1": 1,
    "CAN_OPENING_2": 2,
    "CAN_OPEN": 3,

    "FISH_VERTICAL": 4,
    "FISH_DRAG_LEFT": 5,
    "FISH_DRAG_RIGHT": 6,

    "FISH_HORIZ_RIGHT": 7,
    "FISH_HORIZ_LEFT": 8
}

FILTERS = [
    {"name": "Original", "color": (0, 0, 0), "alpha": 0.0, "border": (255, 255, 255)},
    {"name": "Warm Retro", "color": (30, 80, 150), "alpha": 0.25, "border": (180, 220, 255)},
    {"name": "Cyberpunk", "color": (150, 50, 0), "alpha": 0.3, "border": (255, 0, 255)},
    {"name": "Pastel Pink", "color": (180, 105, 255), "alpha": 0.25, "border": (200, 180, 255)},
    {"name": "Vintage Sepia", "color": (20, 66, 112), "alpha": 0.35, "border": (150, 200, 210)},
]


class SpriteSheetManager:
    def __init__(self, filename, sprite_dict, cols, rows):
        self.frames = {}
        self.sprite_dict = sprite_dict
        
        if os.path.exists(filename):
            sheet = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
            sheet_h, sheet_w = sheet.shape[:2]
            actual_w = sheet_w // cols
            actual_h = sheet_h // rows

            raw_frames = []
            for r in range(rows):
                for c in range(cols):
                    x = c * actual_w
                    y = r * actual_h
                    raw_frames.append(sheet[y:y+actual_h, x:x+actual_w])

            for name, idx in self.sprite_dict.items():
                if idx < len(raw_frames):
                    self.frames[name] = raw_frames[idx]
                else:
                    self.frames[name] = raw_frames[0]
            print(f"[Success] Loaded '{filename}' ({actual_w}x{actual_h} px grid).")
        else:
            print(f"[Warning] '{filename}' not found. Generating fallbacks.")
            self._generate_fallbacks()

    def _generate_fallbacks(self):
        for name in self.sprite_dict.keys():
            img = np.zeros((256, 256, 4), dtype=np.uint8)
            cv2.circle(img, (128, 128), 70, (100, 200, 255, 255), -1)
            cv2.putText(img, name[:8], (30, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0, 255), 2)
            self.frames[name] = img

    def get_frame(self, name, target_width=130):
        frame = self.frames.get(name, list(self.frames.values())[0])
        h, w = frame.shape[:2]
        scale = target_width / float(w)
        return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def overlay_image(background, foreground, px, py):
    bh, bw = background.shape[:2]
    fh, fw = foreground.shape[:2]

    x1, y1 = max(0, px), max(0, py)
    x2, y2 = min(bw, px + fw), min(bh, py + fh)

    fg_x1, fg_y1 = max(0, -px), max(0, -py)
    fg_x2, fg_y2 = fg_x1 + (x2 - x1), fg_y1 + (y2 - y1)

    if x1 >= x2 or y1 >= y2:
        return background

    if foreground.shape[2] == 4:
        alpha_fg = foreground[fg_y1:fg_y2, fg_x1:fg_x2, 3] / 255.0
        alpha_bg = 1.0 - alpha_fg

        for c in range(0, 3):
            background[y1:y2, x1:x2, c] = (
                alpha_fg * foreground[fg_y1:fg_y2, fg_x1:fg_x2, c] +
                alpha_bg * background[y1:y2, x1:x2, c]
            )
    else:
        background[y1:y2, x1:x2] = foreground[fg_y1:fg_y2, fg_x1:fg_x2, :3]

    return background


class Platform:
    def __init__(self, x, y, width=220, height=20):
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def draw(self, img):
        px1, py1 = int(self.x - self.width//2), int(self.y)
        px2, py2 = int(self.x + self.width//2), int(self.y + self.height)
        cv2.rectangle(img, (px1, py1), (px2, py2), (42, 42, 165), -1)
        cv2.rectangle(img, (px1, py1), (px2, py1 + 6), (100, 220, 100), -1)


class Ventilator:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.spawn_time = time.time()

    def draw(self, img):
        cv2.rectangle(img, (int(self.x - 35), int(self.y)), (int(self.x + 35), int(self.y + 24)), (70, 70, 70), -1)
        offset = int((time.time() * 35) % 60)
        cv2.line(img, (int(self.x - 18), int(self.y - offset)), (int(self.x - 18), int(self.y - offset - 20)), (255, 255, 200), 2)
        cv2.line(img, (int(self.x + 18), int(self.y - offset - 15)), (int(self.x + 18), int(self.y - offset - 35)), (255, 255, 200), 2)


def generate_qr_code(data, size=(110, 110)):
    qr = qrcode.QRCode(version=1, error_correction=qrcode.constants.ERROR_CORRECT_L, box_size=4, border=1)
    qr.add_data(data)
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white").convert('RGB')
    qr_np = np.array(qr_img)
    qr_np = cv2.cvtColor(qr_np, cv2.COLOR_RGB2BGR)
    return cv2.resize(qr_np, size)


def create_photo_strip(captured_frames, qr_data_url="https://example.com/my-cat-photo-strip"):
    strip_w = 380
    single_h = 240
    header_h = 60
    footer_h = 150
    total_h = header_h + (single_h * 4) + footer_h + (15 * 5)

    strip = np.ones((total_h, strip_w, 3), dtype=np.uint8) * 245

    cv2.putText(strip, "CAT PHOTO BOOTH", (strip_w // 2 - 130, 42),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)

    curr_y = header_h
    for frame in captured_frames:
        resized = cv2.resize(frame, (strip_w - 30, single_h))
        strip[curr_y:curr_y + single_h, 15:strip_w - 15] = resized
        cv2.rectangle(strip, (15, curr_y), (strip_w - 15, curr_y + single_h), (180, 180, 180), 2)
        curr_y += single_h + 12

    qr_img = generate_qr_code(qr_data_url, size=(100, 100))
    qr_y = total_h - footer_h + 10
    strip[qr_y:qr_y + 100, strip_w // 2 - 50: strip_w // 2 + 50] = qr_img

    cv2.putText(strip, "SCAN FOR PHOTOS", (strip_w // 2 - 80, total_h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1, cv2.LINE_AA)

    return strip


def main():
    cap = None
    for index in [1, 0]:
        temp_cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if temp_cap.isOpened():
            ret, frame = temp_cap.read()
            if ret and frame is not None:
                cap = temp_cap
                break
            temp_cap.release()
            
        temp_cap = cv2.VideoCapture(index, cv2.CAP_ANY)
        if temp_cap.isOpened():
            ret, frame = temp_cap.read()
            if ret and frame is not None:
                cap = temp_cap
                break
            temp_cap.release()

    if cap is None:
        print("[Error] Could not open webcam!")
        return

    SCREEN_W, SCREEN_H = 1280, 720
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SCREEN_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SCREEN_H)

    window_name = "Pilot Cat Interactive Booth"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    is_fullscreen = True

    hands = mp_hands.Hands(model_complexity=0, min_detection_confidence=0.5, max_num_hands=2)
    pose = mp_pose.Pose(model_complexity=0, min_detection_confidence=0.5)

    cat_sprites = SpriteSheetManager("cat_sprites.png", CAT_SPRITE_DICT, cols=4, rows=5)
    food_sprites = SpriteSheetManager("Cat_food.png", FOOD_SPRITE_DICT, cols=3, rows=3)

    ground_y = 650.0
    CEILING_Y = 80.0
    MAX_UPWARD_VELOCITY = -8.0

    cat_x, cat_y = 640.0, ground_y
    velocity_y = 0.0
    gravity = 0.55
    parachute_drag = 0.18
    is_grabbed = False

    platforms = [Platform(350, 480, 240), Platform(930, 360, 240)]
    ventilators = []

    can_box_rect = (1050, 500, 1220, 600)
    can_state = "CAN_CLOSED"
    can_anim_start = 0.0

    holding_treat = False
    treat_hand_idx = None
    treat_pos = None
    last_treat_pos = None
    drag_direction = "FISH_VERTICAL"

    active_treat = None

    is_eating = False
    heart_anim_start = 0.0

    anim_timer = time.time()
    idle_toggle = False

    is_photo_booth_mode = False
    last_heart_trigger_time = 0.0
    TRIGGER_COOLDOWN = 3.0
    filter_idx = 0

    prev_hand_x = None
    last_swipe_time = time.time()

    shoot_state = "IDLE"
    countdown_start = 0.0
    captured_photos = []
    final_photostrip = None
    slide_progress = 0.0

    print("=== Pilot Cat & Photo Booth Running ===")
    print(" - Make a HAND HEART pose to toggle Photo Booth Mode!")
    print(" - Make a HAND HEART pose again while in Photo Booth Mode to start a 5s countdown!")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        pose_res = pose.process(rgb)
        hand_res = hands.process(rgb)

        head_center = None
        if pose_res.pose_landmarks:
            nose = pose_res.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
            head_center = (int(nose.x * w), int(max(30, (nose.y * h) - 60)))

        flat_hand_pos = None
        pinch_hands = {}
        hand_positions = []

        if hand_res.multi_hand_landmarks:
            for idx, hand_lms in enumerate(hand_res.multi_hand_landmarks):
                mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                pts = hand_lms.landmark
                idx_tip = (int(pts[8].x * w), int(pts[8].y * h))
                thumb_tip = (int(pts[4].x * w), int(pts[4].y * h))
                wrist = (int(pts[0].x * w), int(pts[0].y * h))

                hand_positions.append(idx_tip)

                if math.hypot(idx_tip[0] - thumb_tip[0], idx_tip[1] - thumb_tip[1]) < 45:
                    pinch_hands[idx] = idx_tip

                if pts[8].y < wrist[1] and pts[12].y < wrist[1] and pts[16].y < wrist[1]:
                    flat_hand_pos = (int(pts[9].x * w), int(pts[9].y * h))

        if len(hand_positions) == 2:
            h1, h2 = hand_positions[0], hand_positions[1]
            dist = math.hypot(h1[0] - h2[0], h1[1] - h2[1])

            if dist < 70 and (time.time() - last_heart_trigger_time > TRIGGER_COOLDOWN):
                last_heart_trigger_time = time.time()

                if not is_photo_booth_mode:
                    is_photo_booth_mode = True
                    shoot_state = "IDLE"
                else:
                    if shoot_state == "IDLE":
                        shoot_state = "COUNTDOWN"
                        countdown_start = time.time()
                        captured_photos = []

        if is_photo_booth_mode and hand_positions:
            primary_x = hand_positions[0][0]
            if prev_hand_x is not None and (time.time() - last_swipe_time > 0.8):
                dx = primary_x - prev_hand_x
                if dx > 130:  # Swipe Right
                    filter_idx = (filter_idx - 1) % len(FILTERS)
                    last_swipe_time = time.time()
                elif dx < -130:  # Swipe Left
                    filter_idx = (filter_idx + 1) % len(FILTERS)
                    last_swipe_time = time.time()
            prev_hand_x = primary_x

        bx1, by1, bx2, by2 = can_box_rect

        if not is_photo_booth_mode:
            if not holding_treat:
                for h_idx, p_pos in pinch_hands.items():
                    if bx1 <= p_pos[0] <= bx2 and by1 <= p_pos[1] <= by2:
                        holding_treat = True
                        treat_hand_idx = h_idx
                        can_state = "CAN_OPEN"
                        can_anim_start = time.time()
                        break

            if can_state == "CAN_OPEN" and time.time() - can_anim_start > 3.0:
                can_state = "CAN_CLOSED"

            if holding_treat:
                if treat_hand_idx in pinch_hands:
                    treat_pos = pinch_hands[treat_hand_idx]
                    
                    if last_treat_pos:
                        dx = treat_pos[0] - last_treat_pos[0]
                        if dx < -4:
                            drag_direction = "FISH_DRAG_LEFT"
                        elif dx > 4:
                            drag_direction = "FISH_DRAG_RIGHT"
                        else:
                            drag_direction = "FISH_VERTICAL"
                    last_treat_pos = treat_pos

                    if flat_hand_pos and math.hypot(treat_pos[0] - flat_hand_pos[0], treat_pos[1] - flat_hand_pos[1]) < 60:
                        facing = "FISH_HORIZ_RIGHT" if random.random() > 0.5 else "FISH_HORIZ_LEFT"
                        active_treat = {"x": flat_hand_pos[0], "y": flat_hand_pos[1], "type": "HAND", "facing": facing}
                        holding_treat = False

                    elif head_center and math.hypot(treat_pos[0] - head_center[0], treat_pos[1] - head_center[1]) < 70:
                        facing = "FISH_HORIZ_RIGHT" if random.random() > 0.5 else "FISH_HORIZ_LEFT"
                        active_treat = {"x": head_center[0], "y": head_center[1], "type": "HEAD", "facing": facing}
                        holding_treat = False

                    else:
                        for p in platforms:
                            if abs(treat_pos[0] - p.x) < p.width//2 and abs(treat_pos[1] - p.y) < 35:
                                facing = "FISH_HORIZ_RIGHT" if treat_pos[0] >= p.x else "FISH_HORIZ_LEFT"
                                active_treat = {"x": p.x, "y": p.y - 15, "type": "PLATFORM", "facing": facing}
                                holding_treat = False
                                break
                else:
                    holding_treat = False
                    last_treat_pos = None

            if active_treat:
                if active_treat["type"] == "HAND" and flat_hand_pos:
                    active_treat["x"], active_treat["y"] = flat_hand_pos[0], flat_hand_pos[1]
                elif active_treat["type"] == "HEAD" and head_center:
                    active_treat["x"], active_treat["y"] = head_center[0], head_center[1]

        for p_pos in pinch_hands.values():
            if math.hypot(p_pos[0] - cat_x, p_pos[1] - cat_y) < 60:
                is_grabbed = True
                cat_x, cat_y = float(p_pos[0]), float(p_pos[1])
                velocity_y = 0
                break
        else:
            is_grabbed = False

        if not is_grabbed:
            target_x, target_y = cat_x, cat_y
            has_target = False

            if active_treat and not is_photo_booth_mode:
                target_x, target_y = active_treat["x"], active_treat["y"]
                has_target = True

            for v in ventilators:
                if abs(cat_x - v.x) < 55 and cat_y < v.y:
                    if cat_y > CEILING_Y:
                        velocity_y -= 0.85
                        velocity_y = max(MAX_UPWARD_VELOCITY, velocity_y)
                    else:
                        velocity_y = max(0.0, velocity_y)

            is_falling = velocity_y > 1.0
            if is_falling:
                velocity_y += (gravity * parachute_drag)
            else:
                velocity_y += gravity

            cat_y += velocity_y

            if cat_y <= CEILING_Y:
                cat_y = CEILING_Y
                velocity_y = max(0.0, velocity_y)

            if has_target:
                dist = math.hypot(target_x - cat_x, target_y - cat_y)

                if dist < 200 and cat_y >= ground_y - 15:
                    velocity_y = -14.0

                elif target_y < cat_y - 140 and len(ventilators) == 0:
                    ventilators.append(Ventilator(cat_x, ground_y))

                elif abs(target_x - cat_x) > 220 and 100 < cat_y < 500 and random.random() < 0.05:
                    velocity_y = -10.0

                cat_x += (target_x - cat_x) * 0.07

            if active_treat and math.hypot(cat_x - active_treat["x"], cat_y - active_treat["y"]) < 50:
                active_treat = None
                is_eating = True
                heart_anim_start = time.time()

            if cat_y >= ground_y:
                cat_y = ground_y
                velocity_y = 0

            if not is_photo_booth_mode:
                for p in platforms:
                    if abs(cat_x - p.x) < (p.width // 2) and (p.y - 15 <= cat_y <= p.y + 15) and velocity_y >= 0:
                        cat_y = p.y
                        velocity_y = 0

        ventilators = [v for v in ventilators if time.time() - v.spawn_time < 5.0]

        if head_center:
            cv2.circle(frame, head_center, 40, (255, 255, 0), 2)

        if not is_photo_booth_mode:
            for p in platforms:
                p.draw(frame)
            for v in ventilators:
                v.draw(frame)

            can_sprite_name = can_state if can_state == "CAN_CLOSED" else "CAN_OPEN"
            can_img = food_sprites.get_frame(can_sprite_name, target_width=250)
            frame = overlay_image(frame, can_img, bx1, by1)

            if holding_treat and treat_pos:
                fish_img = food_sprites.get_frame(drag_direction, target_width=300)
                fw, fh = fish_img.shape[1], fish_img.shape[0]
                frame = overlay_image(frame, fish_img, treat_pos[0] - fw//2, treat_pos[1] - fh//2)

            if active_treat:
                placed_fish_img = food_sprites.get_frame(active_treat["facing"], target_width=300)
                fw, fh = placed_fish_img.shape[1], placed_fish_img.shape[0]
                frame = overlay_image(frame, placed_fish_img, int(active_treat["x"]) - fw//2, int(active_treat["y"]) - fh//2)

        if is_grabbed:
            current_sprite = "GRABBED"
        elif is_eating:
            elapsed = time.time() - heart_anim_start
            if elapsed < 1.0:
                step = int((elapsed / 1.0) * 9)
                step = max(0, min(9, step))
                current_sprite = f"HEART_{step}"
            else:
                is_eating = False
                current_sprite = "IDLE_DOT"
        elif velocity_y > 1.0:
            current_sprite = "PARACHUTE"
        elif velocity_y < 0:
            current_sprite = "JUMP"
        else:
            time_now = time.time()
            if time_now - anim_timer > 0.3:
                idle_toggle = not idle_toggle
                anim_timer = time_now
            current_sprite = "IDLE_DOT" if idle_toggle else "IDLE_TRIANGLE"

        cat_img = cat_sprites.get_frame(current_sprite, target_width=160)
        cw, ch = cat_img.shape[1], cat_img.shape[0]
        frame = overlay_image(frame, cat_img, int(cat_x - cw//2), int(cat_y - ch + 10))

        if is_photo_booth_mode:
            curr_filter = FILTERS[filter_idx]

            if curr_filter["alpha"] > 0:
                overlay = np.full_like(frame, curr_filter["color"], dtype=np.uint8)
                frame = cv2.addWeighted(overlay, curr_filter["alpha"], frame, 1.0 - curr_filter["alpha"], 0)

            cv2.rectangle(frame, (15, 15), (w - 15, h - 15), curr_filter["border"], 5)
            cv2.putText(frame, f"FILTER: {curr_filter['name'].upper()}", (35, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, curr_filter["border"], 2, cv2.LINE_AA)

            if shoot_state == "IDLE":
                cv2.putText(frame, "PHOTO BOOTH MODE ACTIVE", (w // 2 - 180, 50),
                            cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, "Swipe hand left/right to change filters | Make Hand Heart to Start 5s Photo Session!", 
                            (40, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

            elif shoot_state == "COUNTDOWN":
                elapsed = time.time() - countdown_start
                remaining = 5 - int(elapsed)

                if remaining > 0:
                    cv2.putText(frame, str(remaining), (w // 2 - 40, h // 2 + 30),
                                cv2.FONT_HERSHEY_DUPLEX, 4.0, (255, 255, 255), 8, cv2.LINE_AA)
                else:
                    captured_photos.append(frame.copy())
                    if len(captured_photos) < 4:
                        countdown_start = time.time()
                    else:
                        final_photostrip = create_photo_strip(captured_photos)
                        shoot_state = "SLIDING_OUT"
                        slide_progress = 0.0

            elif shoot_state == "SLIDING_OUT":
                slide_progress = min(1.0, slide_progress + 0.04)

                sh, sw = final_photostrip.shape[:2]
                target_h = int(sh * 0.55)
                target_w = int(sw * 0.55)
                scaled_strip = cv2.resize(final_photostrip, (target_w, target_h))

                visible_h = int(target_h * slide_progress)
                if visible_h > 0:
                    start_x = w - target_w - 40
                    frame[30:30 + visible_h, start_x:start_x + target_w] = scaled_strip[:visible_h, :]
                    cv2.rectangle(frame, (start_x, 30), (start_x + target_w, 30 + visible_h), (60, 60, 60), 2)

                if slide_progress >= 1.0:
                    cv2.putText(frame, "Make Hand Heart to Shoot Again!", (w - target_w - 120, target_h + 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
        elif key == ord('f'):
            is_fullscreen = not is_fullscreen
            prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, prop)
        elif key == ord('p'):
            is_photo_booth_mode = not is_photo_booth_mode
            shoot_state = "IDLE"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()