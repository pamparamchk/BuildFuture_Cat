import cv2
import numpy as np
import time
import math
import random
import os
import datetime

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
except ImportError:
    raise ImportError("Please run: pip install opencv-python mediapipe pillow")


CAT_SPRITE_DICT = {
    "IDLE_DOT": 0, "IDLE_TRIANGLE": 1, "IDLE_CLOSED_EYES": 2, "PARACHUTE": 3,
    "SLEEP_1Z": 4, "SLEEP_2Z": 5, "SLEEP_3Z": 6, "ALARM": 7, "SIGH_1": 8, "SIGH_2": 9,
    "HEART_0": 10, "HEART_1": 11, "HEART_2": 12, "HEART_3": 13, "HEART_4": 14, 
    "HEART_5": 15, "HEART_6": 16, "HEART_7": 17, "HEART_8": 18, "HEART_9": 19,
    "WALK_0": 21, "WALK_1": 22, "WALK_2": 23, "WALK_3": 24, "WALK_4": 25, "WALK_5": 26,
    "GRABBED": 27, "JUMP_PREP_0": 28, "JUMP_PREP_1": 29, "JUMP_PREP_2": 30,
    "JUMP_CLOSED": 31, "JUMP_OPEN": 32,
}

FOOD_SPRITE_DICT = {
    "CAN_CLOSED": 0, "CAN_OPENING_1": 1, "CAN_OPENING_2": 2, "CAN_OPEN": 3,
    "FISH_VERTICAL": 4, "FISH_DRAG_LEFT": 5, "FISH_DRAG_RIGHT": 6,
    "FISH_HORIZ_RIGHT": 7, "FISH_HORIZ_LEFT": 8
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


def is_ok_sign(pts):
    """Checks if a hand forms an 'OK' sign (Thumb and Index tips touching, other 3 fingers open)."""
    idx_tip, thumb_tip = pts[8], pts[4]
    touching = math.hypot(idx_tip.x - thumb_tip.x, idx_tip.y - thumb_tip.y) < 0.05

    middle_open = pts[12].y < pts[10].y
    ring_open = pts[16].y < pts[14].y
    pinky_open = pts[20].y < pts[18].y

    return touching and middle_open and ring_open and pinky_open


def create_photo_strip(captured_frames):
    today_str = datetime.date.today().strftime("%Y-%m-%d")
    output_dir = os.path.join("photo_strips", today_str)
    os.makedirs(output_dir, exist_ok=True)

    img_w, img_h = 640, 360
    margin = 40
    header_space = 30
    footer_space = 90

    total_w = img_w + (margin * 2)
    total_h = margin + header_space + (img_h * 5) + (margin * 4) + footer_space

    strip = np.full((total_h, total_w, 3), (220, 235, 245), dtype=np.uint8)

    y_offset = margin + header_space
    for frame in captured_frames:
        resized = cv2.resize(frame, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
        strip[y_offset:y_offset + img_h, margin:margin + img_w] = resized
        y_offset += img_h + margin

    cv2.putText(strip, f"PHOTO BOOTH - {today_str}", (margin + 80, total_h - 35),
                cv2.FONT_HERSHEY_TRIPLEX, 1.0, (80, 80, 80), 2, cv2.LINE_AA)

    filename = os.path.join(output_dir, f"strip_{int(time.time())}.png")
    cv2.imwrite(filename, strip)
    print(f"[Photo Booth] Photo strip saved to: {filename}")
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

    cat_sprites = SpriteSheetManager("cat_sprites.png", CAT_SPRITE_DICT, cols=6, rows=6)
    food_sprites = SpriteSheetManager("Cat_food.png", FOOD_SPRITE_DICT, cols=3, rows=3)

    ground_y = 650.0
    CEILING_Y = 80.0
    MAX_UPWARD_VELOCITY = -8.0

    cat_x, cat_y = 640.0, ground_y
    velocity_y = 0.0
    gravity = 0.55
    parachute_drag = 0.18
    is_grabbed = False
    facing_right = False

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

    walk_frame_idx = 0
    last_walk_time = time.time()
    is_jump_charging = False
    jump_charge_start = 0.0
    ai_target_x = 640.0
    last_ai_decision = time.time()

    is_photo_booth_mode = False
    portal_active = False
    filter_idx = 0
    last_gesture_toggle_time = time.time()

    is_photo_session_active = False
    session_photos = []
    current_photo_index = 0
    countdown_start_time = None
    photo_taken_flash_until = 0.0

    preview_strip_img = None
    preview_until = 0.0

    double_ok_hold_start = None

    prev_hand_x = None
    last_swipe_time = time.time()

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

        pinch_hands = {}
        detected_hands = []
        ok_hand_count = 0

        if hand_res.multi_hand_landmarks:
            for idx, hand_lms in enumerate(hand_res.multi_hand_landmarks):
                mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                pts = hand_lms.landmark
                idx_tip = (int(pts[8].x * w), int(pts[8].y * h))
                thumb_tip = (int(pts[4].x * w), int(pts[4].y * h))
                
                is_pinched = math.hypot(idx_tip[0] - thumb_tip[0], idx_tip[1] - thumb_tip[1]) < 45

                if is_ok_sign(pts):
                    ok_hand_count += 1

                detected_hands.append({
                    "index": idx_tip, 
                    "thumb": thumb_tip, 
                    "x": idx_tip[0], 
                    "is_pinched": is_pinched
                })

                if is_pinched:
                    pinch_hands[idx] = idx_tip

        portal_pts = None

        if len(detected_hands) == 2:
            h1, h2 = sorted(detected_hands, key=lambda item: item["x"])
            hand_dist = math.hypot(h1["index"][0] - h2["index"][0], h1["index"][1] - h2["index"][1])
            
            if h1["is_pinched"] and h2["is_pinched"] and hand_dist < 120:
                portal_active = True

            if portal_active:
                pt_A, pt_B = h1["index"], h2["index"]
                pt_C, pt_D = h1["thumb"], h2["thumb"]

                portal_pts = np.array([
                    [pt_A[0] - 20, pt_A[1] - 40],
                    [pt_B[0] + 20, pt_B[1] - 40],
                    [pt_B[0] + 20, pt_D[1] + 40],
                    [pt_A[0] - 20, pt_C[1] + 40]
                ], dtype=np.int32)

                area = cv2.contourArea(portal_pts)

                if area > 100000 and (time.time() - last_gesture_toggle_time > 1.5):
                    is_photo_booth_mode = not is_photo_booth_mode
                    portal_active = False
                    last_gesture_toggle_time = time.time()
        else:
            portal_active = False

        both_hands_ok = (ok_hand_count >= 2)

        if is_photo_booth_mode and not is_photo_session_active and time.time() > preview_until:
            if both_hands_ok:
                if double_ok_hold_start is None:
                    double_ok_hold_start = time.time()
                
                hold_duration = time.time() - double_ok_hold_start

                progress = min(1.0, hold_duration / 2.0)
                bar_w = int(300 * progress)
                cv2.rectangle(frame, (w // 2 - 150, h - 90), (w // 2 + 150, h - 70), (50, 50, 50), -1)
                cv2.rectangle(frame, (w // 2 - 150, h - 90), (w // 2 - 150 + bar_w, h - 70), (0, 255, 0), -1)
                cv2.putText(frame, f"HOLD BOTH OK SIGNS ({2.0 - hold_duration:.1f}s)", (w // 2 - 140, h - 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

                if hold_duration >= 2.0 and (time.time() - photo_taken_flash_until > 2.0):
                    is_photo_session_active = True
                    session_photos = []
                    current_photo_index = 0
                    countdown_start_time = time.time()
                    double_ok_hold_start = None
            else:
                double_ok_hold_start = None
        if is_photo_booth_mode and detected_hands and not is_photo_session_active:
            primary_x = detected_hands[0]["x"]
            if prev_hand_x is not None and (time.time() - last_swipe_time > 0.8):
                dx = primary_x - prev_hand_x
                if dx > 130:
                    filter_idx = (filter_idx - 1) % len(FILTERS)
                    last_swipe_time = time.time()
                elif dx < -130:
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
                else:
                    drop_x = treat_pos[0] if treat_pos else 640
                    drop_y = ground_y - 15
                    for p in platforms:
                        if abs(drop_x - p.x) < p.width // 2:
                            drop_y = p.y - 15
                            break
                    active_treat = {"x": drop_x, "y": drop_y, "type": "PLATFORM", "facing": "FISH_HORIZ_RIGHT"}
                    holding_treat = False
                    treat_pos = None

        for p_pos in pinch_hands.values():
            if math.hypot(p_pos[0] - cat_x, p_pos[1] - cat_y) < 60:
                is_grabbed = True
                cat_x, cat_y = float(p_pos[0]), float(p_pos[1])
                velocity_y = 0
                break
        else:
            is_grabbed = False

        if not is_grabbed:
            if not active_treat and time.time() - last_ai_decision > 4.0:
                last_ai_decision = time.time()
                choice = random.random()
                if choice < 0.5:
                    ai_target_x = random.uniform(150, 1130)
                elif choice < 0.8:
                    chosen_p = random.choice(platforms)
                    ai_target_x = chosen_p.x

            target_x = active_treat["x"] if active_treat else ai_target_x

            target_platform = None
            for p in platforms:
                if abs(target_x - p.x) < p.width // 2:
                    target_platform = p
                    break

            if target_platform and (cat_y > target_platform.y + 100):
                if abs(cat_x - target_platform.x) < 150 and len(ventilators) == 0:
                    ventilators.append(Ventilator(cat_x, ground_y - 25))

            for v in ventilators:
                if abs(cat_x - v.x) < 55 and cat_y <= v.y:
                    velocity_y -= 0.85
                    velocity_y = max(MAX_UPWARD_VELOCITY, velocity_y)

            is_falling = velocity_y > 1.0
            if is_falling:
                velocity_y += (gravity * parachute_drag)
            else:
                velocity_y += gravity

            cat_y += velocity_y

            if cat_y <= CEILING_Y:
                cat_y = CEILING_Y
                velocity_y = max(0.0, velocity_y)

            dist_x = target_x - cat_x
            if abs(dist_x) > 15:
                facing_right = (dist_x > 0)
                cat_x += (1.0 if dist_x > 0 else -1.0) * 2.5
                
                if time.time() - last_walk_time > 0.12:
                    walk_frame_idx = (walk_frame_idx + 1) % 6
                    last_walk_time = time.time()

            if not is_jump_charging and abs(dist_x) > 120 and random.random() < 0.02 and cat_y >= ground_y - 15:
                is_jump_charging = True
                jump_charge_start = time.time()

            if is_jump_charging:
                if time.time() - jump_charge_start > 0.4:
                    velocity_y = -13.0
                    is_jump_charging = False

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
            if elapsed < 1.5:
                step = max(0, min(9, int((elapsed / 1.5) * 10)))
                current_sprite = f"HEART_{step}"
            else:
                is_eating = False
                current_sprite = "IDLE_DOT"
        elif is_jump_charging:
            elapsed_charge = time.time() - jump_charge_start
            step = max(0, min(2, int((elapsed_charge / 0.4) * 3)))
            current_sprite = f"JUMP_PREP_{step}"
        elif velocity_y < -1.0:
            current_sprite = "JUMP_OPEN"
        elif velocity_y > 1.0:
            current_sprite = "PARACHUTE"
        elif abs(target_x - cat_x) > 15:
            current_sprite = f"WALK_{walk_frame_idx}"
        else:
            current_sprite = "IDLE_DOT"

        cat_img = cat_sprites.get_frame(current_sprite, target_width=160)
        
        if facing_right:
            cat_img = cv2.flip(cat_img, 1)

        cw, ch = cat_img.shape[1], cat_img.shape[0]
        grab_offset_y = 35 if is_grabbed else 10
        frame = overlay_image(frame, cat_img, int(cat_x - cw//2), int(cat_y - ch + grab_offset_y))

        if portal_pts is not None and not is_photo_booth_mode:
            cv2.polylines(frame, [portal_pts], isClosed=True, color=(255, 0, 255), thickness=3)

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [portal_pts], 255)

            curr_filter = FILTERS[filter_idx]
            filter_overlay = np.full_like(frame, curr_filter["color"], dtype=np.uint8)
            tinted_frame = cv2.addWeighted(filter_overlay, 0.45, frame, 0.55, 0)
            
            frame = np.where(mask[:, :, None] == 255, tinted_frame, frame)

        if is_photo_booth_mode:
            curr_filter = FILTERS[filter_idx]
            if curr_filter["alpha"] > 0:
                overlay = np.full_like(frame, curr_filter["color"], dtype=np.uint8)
                frame = cv2.addWeighted(overlay, curr_filter["alpha"], frame, 1.0 - curr_filter["alpha"], 0)

            cv2.rectangle(frame, (15, 15), (w - 15, h - 15), curr_filter["border"], 5)
            cv2.putText(frame, f"FILTER: {curr_filter['name'].upper()}", (35, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, curr_filter["border"], 2, cv2.LINE_AA)
            cv2.putText(frame, "Trigger: Hold 2 OK Signs for 2s OR Press 'P'", (35, h - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            if portal_pts is not None:
                cv2.polylines(frame, [portal_pts], isClosed=True, color=(0, 255, 255), thickness=3)

            if is_photo_session_active and countdown_start_time is not None:
                elapsed_cd = time.time() - countdown_start_time
                remaining = 3 - int(elapsed_cd)

                cv2.putText(frame, f"SHOT {current_photo_index + 1} / 5", (w - 240, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

                if remaining > 0:
                    cv2.putText(frame, str(remaining), (w // 2 - 40, h // 2 + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 255, 255), 8, cv2.LINE_AA)
                else:
                    session_photos.append(frame.copy())
                    current_photo_index += 1
                    photo_taken_flash_until = time.time() + 0.25

                    if current_photo_index >= 5:
                        preview_strip_img = create_photo_strip(session_photos)
                        preview_until = time.time() + 5.0
                        is_photo_session_active = False
                        countdown_start_time = None
                    else:
                        countdown_start_time = time.time()

            if time.time() < photo_taken_flash_until:
                frame = np.full_like(frame, 255)

        if time.time() < preview_until and preview_strip_img is not None:
            ph, pw = preview_strip_img.shape[:2]
            scale = (h - 80) / float(ph)
            disp_w = int(pw * scale)
            disp_h = int(ph * scale)

            resized_strip = cv2.resize(preview_strip_img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

            px = (w - disp_w) // 2
            py = (h - disp_h) // 2

            frame = overlay_image(frame, resized_strip, px, py)

            time_left = int(preview_until - time.time()) + 1
            cv2.putText(frame, f"PHOTO STRIP SAVED! Closing in {time_left}s", (px, py - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
        elif key == ord('f'):
            is_fullscreen = not is_fullscreen
            prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, prop)
        elif key in (ord('p'), ord('P')):
            if is_photo_booth_mode and not is_photo_session_active and time.time() > preview_until:
                is_photo_session_active = True
                session_photos = []
                current_photo_index = 0
                countdown_start_time = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()