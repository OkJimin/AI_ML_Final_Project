"""
Demo video: the final model on the independent test videos and the self-filmed video,
with labels drawn on every frame.

    python scripts/p7_demo_video.py            # -> results/demo/demo.mp4 (1280x720, 30 fps, no audio)

For every test clip the final checkpoint (checkpoints/final_refined_body_2s_gru.pth, trained on
all 15 training videos) predicts 2 s windows every 0.5 s; probabilities are smoothed over 5 windows
and every frame shows the mean of the windows that cover it (offline: a window also looks ~1 s ahead).
Frames without a prediction (trimmed in data/segments.json, person not detected or cut off by the
image border) are shown as "no prediction".

Layout: video with the 2D skeleton on the left, a panel on the right (true label, prediction,
class probabilities) and a strip at the bottom with the true label and the prediction over the shown part;
wrong frames get a red border.
The squat_t03 parts contain the failures found in the final test. The last four parts are the
self-filmed video (scripts/p10_self_test.py, data/self_videos/self_01.mp4); the face is pixelated
in every frame (also in the blurred background).
Following the course guide, the video carries no model explanation, only the class names.
"""

from pathlib import Path
import json
import subprocess
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p2_create_dataset import TARGET_FPS, SEGMENTS   # noqa: E402
from p4_predict import predict, DEFAULT_CKPT          # noqa: E402
from p5_smoothing import frame_probs                  # noqa: E402
import p10_self_test as selfvid                       # noqa: E402

OUT = ROOT / "results" / "demo" / "demo.mp4"
W, H, FPS = 1280, 720, 30
VID_W, PANEL_X, STRIP_H, CAP_H = 960, 960, 76, 52
FONT = "C:/Windows/Fonts/malgun.ttf"
FONT_B = "C:/Windows/Fonts/malgunbd.ttf"

NAMES = {"jumping_jack": "Jumping jack", "lunge": "Lunge", "squat": "Squat"}
COLORS = {"jumping_jack": (242, 142, 43), "lunge": (78, 121, 167), "squat": (89, 161, 79)}   # RGB
GRAY, RED, GREEN = (120, 120, 120), (220, 50, 47), (60, 170, 90)

PARTS = [                     # (clip, start s, end s); the last three parts contain the failures
    ("jumping_jack_t02", 1.0, 13.0),
    ("squat_t01", 0.0, 19.4),
    ("lunge_t01", 0.0, 14.0),
    ("lunge_t03", 2.5, 15.0),
    ("jumping_jack_t01", 3.5, 11.5),
    ("squat_t03", 8.5, 20.5),
    ("squat_t03", 43.0, 50.0),
    ("squat_t03", 69.0, 76.8),
    ("jumping_jack_s01", 0.0, 14.8),                  # self-filmed: times inside each clip
    ("squat_s01", 0.0, 7.0),
    ("lunge_s01", 0.0, 10.3),
    ("squat_s02", 0.0, 7.5),
]
CLASS_OF = lambda clip: clip.rsplit("_", 1)[0]          # noqa: E731

_fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_B if bold else FONT, size)
    return _fonts[key]


def load_clip(clip):
    cls = CLASS_OF(clip)
    self_clip = clip in selfvid.CLIPS
    folder = "self_processed" if self_clip else "test_processed"
    path = ROOT / "data" / folder / cls / f"{clip}_refined.npy"
    _, prob, start_s, names = predict(path, DEFAULT_CKPT)
    fp = frame_probs(prob, np.round(np.asarray(start_s) * TARGET_FPS).astype(int), 60)
    # self-filmed clips are cut from one video: skeleton of the whole video, times shifted by the clip start
    kp = np.load(selfvid.KEYPOINTS if self_clip else ROOT / "data" / "test_keypoints" / cls / f"{clip}.npz")
    skel = {}
    for row in kp["image"]:
        skel.setdefault(int(row[0]), np.zeros((33, 3)))[int(row[1])] = (row[2], row[3], row[5])
    return {"cls": cls, "names": names, "fp": fp, "skel": skel, "self": self_clip,
            "offset": selfvid.CLIPS[clip][1] if self_clip else 0.0,
            "video": selfvid.VIDEO if self_clip else ROOT / "data" / "test_videos" / cls / f"{clip}.mp4"}


EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30)]


def draw_skeleton(img, pts, ox, oy, sw, sh, color):
    for a, b in EDGES:
        if pts[a, 2] > 0.5 and pts[b, 2] > 0.5:
            pa = (int(ox + pts[a, 0] * sw), int(oy + pts[a, 1] * sh))
            pb = (int(ox + pts[b, 0] * sw), int(oy + pts[b, 1] * sh))
            cv2.line(img, pa, pb, color[::-1], 3, cv2.LINE_AA)
    for j in [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
        if pts[j, 2] > 0.5:
            cv2.circle(img, (int(ox + pts[j, 0] * sw), int(oy + pts[j, 1] * sh)), 4, (255, 255, 255), -1, cv2.LINE_AA)


def card(lines, seconds):
    img = Image.new("RGB", (W, H), (24, 26, 30))
    d = ImageDraw.Draw(img)
    y = (H - sum(int(size * 1.7) for _, size, _, _ in lines)) // 2
    for text, size, bold, color in lines:
        d.text((W // 2, y), text, font=font(size, bold), fill=color, anchor="mt")
        y += int(size * 1.7)
    frame = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return [frame] * int(seconds * FPS)


def label_at(c, t):
    p = c["fp"].get(int(round(t * TARGET_FPS)))
    return None if p is None else p


def reason_no_pred(clip, t):
    segs = SEGMENTS.get(clip, {}).get("segments")
    if segs and not any(a <= t <= b for a, b in segs):
        return "구간 제외 (운동 아님)"
    return "자세 사용 불가 (미검출·화면 밖)"


def render_part(clip, t0, t1, caption, c, writer):
    cap = cv2.VideoCapture(str(c["video"]))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    sw0, sh0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    top, bottom = CAP_H, H - STRIP_H                 # video area between caption bar and strip
    area_h = bottom - top
    scale = min(VID_W / sw0, area_h / sh0)
    vw, vh = int(sw0 * scale), int(sh0 * scale)
    ox, oy = (VID_W - vw) // 2, top + (area_h - vh) // 2
    names, true = c["names"], c["cls"]
    n_out = int((t1 - t0) * FPS)
    strip = []
    for k in range(n_out):
        p = label_at(c, t0 + k / FPS)
        strip.append(None if p is None else names[int(p.argmax())])
    n_pred = sum(s is not None for s in strip)
    n_ok = sum(s == true for s in strip)

    off = c["offset"]                                  # clip start inside the source video (self-filmed)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((off + t0) * src_fps))
    src_idx, frame = int((off + t0) * src_fps) - 1, None
    for k in range(n_out):
        t = t0 + k / FPS
        want = int((off + t) * src_fps)
        while src_idx < want:
            ok, f = cap.read()
            if not ok:
                break
            frame, src_idx = f, src_idx + 1
            if c["self"]:                              # pixelate the face before anything else uses the frame
                near = min(c["skel"], key=lambda i: abs(i - src_idx))
                selfvid.hide_face(frame, c["skel"][near])
        canvas = np.full((H, W, 3), 20, np.uint8)
        if frame is not None:
            # blurred, darkened copy of the frame fills the letterbox (portrait clips)
            bg = cv2.resize(frame, (VID_W, area_h), interpolation=cv2.INTER_AREA)
            bg = cv2.GaussianBlur(bg, (0, 0), 25)
            canvas[top:bottom, :VID_W] = (bg * 0.35).astype(np.uint8)
            canvas[oy:oy + vh, ox:ox + vw] = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_AREA)
        p = label_at(c, t)
        pred = None if p is None else names[int(p.argmax())]
        if src_idx in c["skel"]:
            draw_skeleton(canvas, c["skel"][src_idx], ox, oy, vw, vh, COLORS[pred] if pred else GRAY)

        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        wrong = pred is not None and pred != true
        if wrong:                                          # red frame around the video on errors
            d.rectangle([ox - 2, oy - 2, ox + vw + 1, oy + vh + 1], outline=RED, width=6)
        # caption bar
        d.rectangle([0, 0, VID_W, CAP_H], fill=(0, 0, 0))
        d.text((18, CAP_H // 2), caption, font=font(22, True), fill=(255, 255, 255), anchor="lm")

        # side panel
        x, pw = PANEL_X + 24, W - PANEL_X - 48
        d.rectangle([PANEL_X, 0, W, H - STRIP_H], fill=(32, 34, 40))
        d.text((x, 18), clip, font=font(18, True), fill=(200, 200, 200))
        d.text((W - 24, 18), f"{off + t:5.1f} s", font=font(18), fill=(150, 150, 150), anchor="ra")
        d.line([(x, 52), (x + pw, 52)], fill=(60, 62, 70), width=1)

        d.text((x, 66), "정답", font=font(17), fill=(150, 150, 150))
        d.text((x, 90), NAMES[true], font=font(28, True), fill=COLORS[true])

        d.text((x, 146), "예측", font=font(17), fill=(150, 150, 150))
        box = [x, 172, x + pw, 252]
        if pred is None:
            d.rounded_rectangle(box, 10, fill=(48, 50, 58))
            d.text((x + pw // 2, 200), "예측 없음", font=font(28, True), fill=(170, 170, 170), anchor="mm")
            d.text((x + pw // 2, 234), reason_no_pred(clip, t), font=font(15), fill=(150, 150, 150), anchor="mm")
        else:
            d.rounded_rectangle(box, 10, fill=COLORS[pred])
            d.text((x + pw // 2, 200), NAMES[pred], font=font(32, True), fill=(255, 255, 255), anchor="mm")
            d.text((x + pw // 2, 236), f"확률 {p.max():.2f}", font=font(16), fill=(255, 255, 255), anchor="mm")
            badge = GREEN if not wrong else RED
            d.rounded_rectangle([x + pw - 74, 160, x + pw + 6, 190], 15, fill=badge)
            d.text((x + pw - 34, 175), "오답" if wrong else "정답", font=font(16, True), fill=(255, 255, 255), anchor="mm")

        d.text((x, 280), "클래스 확률", font=font(17), fill=(150, 150, 150))
        for i, n in enumerate(names):
            y = 310 + i * 58
            d.text((x, y), NAMES[n], font=font(19, n == pred), fill=(235, 235, 235) if n == pred else (175, 175, 175))
            if p is not None:
                d.text((x + pw, y), f"{p[i]:.2f}", font=font(19, n == pred), fill=(235, 235, 235), anchor="ra")
            d.rounded_rectangle([x, y + 30, x + pw, y + 44], 7, fill=(55, 57, 65))
            if p is not None and p[i] > 0.03:
                d.rounded_rectangle([x, y + 30, x + max(14, int(pw * p[i])), y + 44], 7, fill=COLORS[n])

        # accuracy of this part so far
        done = strip[:k + 1]
        dp = sum(s is not None for s in done)
        d.line([(x, 494), (x + pw, 494)], fill=(60, 62, 70), width=1)
        d.text((x, 508), "이 장면 정확도", font=font(17), fill=(150, 150, 150))
        acc = sum(s == true for s in done) / dp if dp else None
        d.text((x, 532), "–" if acc is None else f"{acc:.0%}", font=font(34, True),
               fill=(150, 150, 150) if acc is None else (GREEN if acc >= 0.9 else (230, 170, 60) if acc >= 0.7 else RED))
        d.text((x + 110, 548), f"최종 {n_ok / n_pred:.0%}" if n_pred else "", font=font(16), fill=(130, 130, 130))

        # bottom strip: true label row and predicted row over the shown part, playhead
        sy = H - STRIP_H
        d.rectangle([0, sy, W, H], fill=(16, 16, 20))
        bx0, bx1 = 92, W - 20
        bw = bx1 - bx0
        d.text((18, sy + 22), "정답", font=font(15), fill=(160, 160, 160), anchor="lm")
        d.text((18, sy + 50), "예측", font=font(15), fill=(160, 160, 160), anchor="lm")
        d.rectangle([bx0, sy + 14, bx1, sy + 30], fill=COLORS[true])
        for j in range(bw):
            lab = strip[int(j / bw * n_out)]
            col = COLORS[lab] if lab else (55, 55, 60)
            d.line([(bx0 + j, sy + 40), (bx0 + j, sy + 60)], fill=col)
        px = bx0 + int(k / n_out * bw)
        d.polygon([(px - 6, sy + 4), (px + 6, sy + 4), (px, sy + 12)], fill=(255, 255, 255))
        d.rectangle([px - 1, sy + 10, px + 1, sy + 64], fill=(255, 255, 255))
        writer.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR).tobytes())
    cap.release()


class FFmpegWriter:
    def __init__(self, path):
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise SystemExit("ffmpeg not found on PATH")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                   "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", str(path)],
                                  stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, b):
        self.p.stdin.write(b)
        self.frames += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def main():
    # The guide asks for no model explanation in the demo: only the class names at the start.
    writer = FFmpegWriter(OUT)
    for f in card([("스쿼트 · 런지 · 점핑잭", 44, True, (235, 235, 235)),
                   ("Squat · Lunge · Jumping jack", 26, False, (160, 160, 160)),
                   ("주황 = 점핑잭   ·   파랑 = 런지   ·   초록 = 스쿼트   ·   빨간 테두리 = 오답", 20, False, (150, 150, 150))], 4):
        writer.write(f.tobytes())
    cache = {}
    for n, (clip, t0, t1) in enumerate(PARTS, 1):
        if clip not in cache:
            cache[clip] = load_clip(clip)
        print(f"{clip} {t0}-{t1} s")
        kind = "본인 촬영 영상" if cache[clip]["self"] else "테스트 영상"
        render_part(clip, t0, t1, f"{kind} · {clip}", cache[clip], writer)
    writer.close()
    print(f"Saved {OUT}  ({writer.frames / FPS:.1f} s)")


if __name__ == "__main__":
    main()
