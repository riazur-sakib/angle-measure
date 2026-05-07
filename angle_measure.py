"""
Interactive Angle Measurement Tool  (with Crop & Perspective)
====================================================================

MODES
  Angle mode   (default) – click 3 points → measure angle
  Crop mode    (X key)   – drag a rectangle → press ENTER to crop
  Perspective  (P key)   – click 4 corners in order TL→TR→BR→BL
                           → press ENTER to warp to flat rectangle

GLOBAL KEYS  (work in any mode)
  R        – Reset / clear current selection
  U        – Undo last crop / perspective warp
  S        – Save annotated image
  L        – Load image from file
  X        – Switch to Crop mode
  P        – Switch to Perspective mode
  A        – Switch to Angle mode
  Q / ESC  – Quit
"""

import cv2
import numpy as np
import math
import sys
import os
import time

try:
    from tkinter import Tk, filedialog, messagebox
    HAS_TK = True
except ImportError:
    HAS_TK = False


# =====================================================================
#  Global state
# =====================================================================

MODE_ANGLE       = "angle"
MODE_CROP        = "crop"
MODE_PERSPECTIVE = "perspective"

mode         = MODE_ANGLE
points       = []
image_orig   = None        # current working image (clean)
image_disp   = None        # annotated display copy
undo_stack   = []          # list of previous image_orig states (max 20)
angle_result = None

# Crop drag state
crop_start   = None
crop_end     = None
dragging     = False

WINDOW = "Angle Tool  [A]ngle | [X]Crop | [P]erspective"
FONT   = cv2.FONT_HERSHEY_SIMPLEX

C = {
    "angle_line" : (0, 220, 255),
    "angle_arc"  : (50, 200, 50),
    "dot"        : (255, 255, 255),
    "crop_rect"  : (0, 180, 255),
    "persp_line" : (255, 100, 50),
    "persp_dot"  : (255, 200, 50),
    "text_bg"    : (20, 20, 20),
    "text"       : (0, 220, 255),
    "hint"       : (160, 160, 160),
}


# =====================================================================
#  Geometry
# =====================================================================

def calc_angle(p1, vertex, p2):
    v1 = np.array(p1, dtype=float) - np.array(vertex, dtype=float)
    v2 = np.array(p2, dtype=float) - np.array(vertex, dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
    return math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0)))


def order_quad(pts):
    """Return [TL, TR, BR, BL] from 4 unsorted points."""
    pts = np.array(pts, dtype="float32")
    s   = pts.sum(axis=1)
    d   = np.diff(pts, axis=1).ravel()
    tl  = pts[np.argmin(s)]
    br  = pts[np.argmax(s)]
    tr  = pts[np.argmin(d)]
    bl  = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype="float32")


# =====================================================================
#  Drawing
# =====================================================================

def hint_bar(img, top, bottom):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, h-60), (w, h), C["text_bg"], -1)
    cv2.putText(img, top,    (10, h-38), FONT, 0.46, C["hint"], 1, cv2.LINE_AA)
    cv2.putText(img, bottom, (10, h-12), FONT, 0.54, C["text"], 1, cv2.LINE_AA)


def draw_angle_state(img, pts):
    out = img.copy()
    n   = len(pts)
    lbl = ["P1", "Vertex", "P2"]

    for i, p in enumerate(pts):
        cv2.circle(out, p, 7, C["dot"], -1)
        cv2.circle(out, p, 9, C["angle_line"], 2)
        cv2.putText(out, lbl[i], (p[0]+12, p[1]-8), FONT, 0.55, C["angle_line"], 1, cv2.LINE_AA)

    if n >= 2:
        cv2.line(out, pts[0], pts[1], C["angle_line"], 2, cv2.LINE_AA)
    if n == 3:
        cv2.line(out, pts[1], pts[2], C["angle_line"], 2, cv2.LINE_AA)
        vtx = pts[1]
        ang = calc_angle(pts[0], vtx, pts[2])
        d1  = math.hypot(pts[0][0]-vtx[0], pts[0][1]-vtx[1])
        d2  = math.hypot(pts[2][0]-vtx[0], pts[2][1]-vtx[1])
        r   = max(35, min(75, int(min(d1, d2) * 0.35)))
        a1  = math.degrees(math.atan2(pts[0][1]-vtx[1], pts[0][0]-vtx[0]))
        a2  = math.degrees(math.atan2(pts[2][1]-vtx[1], pts[2][0]-vtx[0]))
        sa, ea = min(a1,a2), max(a1,a2)
        if ea - sa > 180:
            sa, ea = ea, sa + 360
        cv2.ellipse(out, vtx, (r,r), 0, sa, ea, C["angle_arc"], 2, cv2.LINE_AA)

        label = f"{ang:.3f} deg"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.9, 2)
        H, W = out.shape[:2]
        tx = max(4, min(vtx[0]-tw//2, W-tw-4))
        ty = max(th+4, min(vtx[1]-r-14, H-68))
        cv2.rectangle(out, (tx-6, ty-th-6), (tx+tw+6, ty+8), C["text_bg"], -1)
        cv2.putText(out, label, (tx, ty), FONT, 0.9, C["angle_line"], 2, cv2.LINE_AA)

    top  = "[A]ngle [X]Crop [P]erspective  |  [R]eset [U]ndo [S]ave [L]oad [Q]uit"
    _hints = ["ANGLE — Click P1 (line end)", "Click P2 = VERTEX (corner)", "Click P3 (line end)"]
    bot  = (f"Angle = {calc_angle(pts[0],pts[1],pts[2]):.3f} deg  |  [R] remeasure"
            if n == 3 else _hints[n])
    hint_bar(out, top, bot)
    return out


def draw_crop_state(img, s, e, is_dragging):
    out = img.copy()
    if s and e:
        x1, y1 = min(s[0],e[0]), min(s[1],e[1])
        x2, y2 = max(s[0],e[0]), max(s[1],e[1])
        # dim outside
        ov = out.copy()
        cv2.rectangle(ov, (0,0), (out.shape[1], out.shape[0]), (0,0,0), -1)
        cv2.rectangle(ov, (x1,y1), (x2,y2), (255,255,255), -1)
        out = cv2.addWeighted(ov, 0.28, out, 0.72, 0)
        # box + corner handles
        cv2.rectangle(out, (x1,y1), (x2,y2), C["crop_rect"], 2)
        mx, my = (x1+x2)//2, (y1+y2)//2
        for hx, hy in [(x1,y1),(x2,y1),(x1,y2),(x2,y2),(mx,y1),(mx,y2),(x1,my),(x2,my)]:
            cv2.rectangle(out, (hx-5,hy-5), (hx+5,hy+5), C["crop_rect"], -1)
        # size label
        cv2.putText(out, f"{x2-x1} x {y2-y1} px",
                    (x1+6, y1-10), FONT, 0.6, C["crop_rect"], 1, cv2.LINE_AA)

    top = "[A]ngle [X]Crop [P]erspective  |  [R]eset [U]ndo [S]ave [L]oad [Q]uit"
    if not s:
        bot = "CROP — Click and drag to draw selection"
    elif is_dragging:
        bot = "CROP — Release mouse to finish"
    else:
        bot = "CROP — Press ENTER to apply  |  R to reset"
    hint_bar(out, top, bot)
    return out


def draw_perspective_state(img, pts):
    out  = img.copy()
    n    = len(pts)
    lbls = ["TL", "TR", "BR", "BL"]

    for i, p in enumerate(pts):
        cv2.circle(out, p, 8, C["persp_dot"], -1)
        cv2.circle(out, p, 11, C["persp_line"], 2)
        cv2.putText(out, lbls[i], (p[0]+12, p[1]-8), FONT, 0.6, C["persp_line"], 1, cv2.LINE_AA)

    if n >= 2:
        for i in range(n-1):
            cv2.line(out, pts[i], pts[i+1], C["persp_line"], 2, cv2.LINE_AA)
    if n == 4:
        poly = np.array(pts, dtype=np.int32)
        ov = out.copy()
        cv2.fillPoly(ov, [poly], (255, 100, 50))
        out = cv2.addWeighted(ov, 0.18, out, 0.82, 0)
        cv2.polylines(out, [poly], True, C["persp_line"], 2, cv2.LINE_AA)

    top   = "[A]ngle [X]Crop [P]erspective  |  [R]eset [U]ndo [S]ave [C]am [L]oad [Q]uit"
    steps = ["PERSPECTIVE — Click Top-Left (TL)",
             "Click Top-Right (TR)",
             "Click Bottom-Right (BR)",
             "Click Bottom-Left (BL)",
             "Press ENTER to warp  |  R to reset"]
    hint_bar(out, top, steps[min(n, 4)])
    return out


# =====================================================================
#  Transformations
# =====================================================================

def apply_crop(img, s, e):
    x1 = max(0, min(s[0], e[0]));  x2 = min(img.shape[1], max(s[0], e[0]))
    y1 = max(0, min(s[1], e[1]));  y2 = min(img.shape[0], max(s[1], e[1]))
    if x2-x1 < 5 or y2-y1 < 5:
        print("[!] Selection too small."); return None
    return img[y1:y2, x1:x2].copy()


def apply_perspective(img, pts):
    src = order_quad(pts)
    tl, tr, br, bl = src
    w = int(max(math.hypot(br[0]-bl[0], br[1]-bl[1]),
                math.hypot(tr[0]-tl[0], tr[1]-tl[1])))
    h = int(max(math.hypot(tr[0]-br[0], tr[1]-br[1]),
                math.hypot(tl[0]-bl[0], tl[1]-bl[1])))
    if w < 5 or h < 5:
        print("[!] Region too small."); return None
    dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")
    M   = cv2.getPerspectiveTransform(src, dst)

    # Transform all 4 corners of the full image to find the true bounding box
    H_img, W_img = img.shape[:2]
    corners = np.array([[0, 0, 1], [W_img-1, 0, 1],
                        [W_img-1, H_img-1, 1], [0, H_img-1, 1]], dtype="float64").T
    warped_corners = M.astype("float64") @ corners
    warped_corners /= warped_corners[2]
    x_min = warped_corners[0].min()
    y_min = warped_corners[1].min()
    x_max = warped_corners[0].max()
    y_max = warped_corners[1].max()

    # Shift M so the top-left of the bounding box lands at (0, 0)
    shift = np.array([[1, 0, -x_min],
                      [0, 1, -y_min],
                      [0, 0,      1]], dtype="float64")
    M_shifted = shift @ M.astype("float64")

    out_w = int(math.ceil(x_max - x_min))
    out_h = int(math.ceil(y_max - y_min))
    return cv2.warpPerspective(img, M_shifted, (out_w, out_h))


# =====================================================================
#  State helpers
# =====================================================================

def refresh():
    global image_disp
    if image_orig is None:
        return
    if mode == MODE_ANGLE:
        image_disp = draw_angle_state(image_orig, points)
    elif mode == MODE_CROP:
        image_disp = draw_crop_state(image_orig, crop_start, crop_end, dragging)
    else:
        image_disp = draw_perspective_state(image_orig, points)
    cv2.imshow(WINDOW, image_disp)


def switch_mode(new_mode):
    global mode, points, crop_start, crop_end, dragging, angle_result
    mode = new_mode
    points = []; crop_start = crop_end = None; dragging = False; angle_result = None
    refresh()
    print(f"[*] Mode → {new_mode.upper()}")


def reset_selection():
    global points, crop_start, crop_end, dragging, angle_result
    points = []; crop_start = crop_end = None; dragging = False; angle_result = None
    refresh()
    print("[*] Selection cleared.")


def push_undo():
    undo_stack.append(image_orig.copy())
    if len(undo_stack) > 20:
        undo_stack.pop(0)


def undo():
    global image_orig, points, crop_start, crop_end, angle_result
    if not undo_stack:
        print("[!] Nothing to undo."); return
    image_orig = undo_stack.pop()
    points = []; crop_start = crop_end = None; angle_result = None
    print(f"[+] Undo → {image_orig.shape[1]}x{image_orig.shape[0]} px")
    refresh()


def confirm_transform():
    global image_orig, points, crop_start, crop_end

    if mode == MODE_CROP:
        if crop_start is None or crop_end is None:
            print("[!] No selection."); return
        result = apply_crop(image_orig, crop_start, crop_end)
        if result is not None:
            push_undo(); image_orig = result
            crop_start = crop_end = None
            print(f"[+] Cropped → {image_orig.shape[1]}x{image_orig.shape[0]} px")
            refresh()

    elif mode == MODE_PERSPECTIVE:
        if len(points) != 4:
            print("[!] Need exactly 4 corner points."); return
        result = apply_perspective(image_orig, points)
        if result is not None:
            push_undo(); image_orig = result
            points = []
            print(f"[+] Warped → {image_orig.shape[1]}x{image_orig.shape[0]} px")
            refresh()


# =====================================================================
#  Mouse callback
# =====================================================================

def mouse_cb(event, x, y, flags, param):
    global points, image_disp, angle_result, crop_start, crop_end, dragging

    if image_orig is None:
        return

    if mode == MODE_ANGLE:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 3:
            points.append((x, y))
            if len(points) == 3:
                angle_result = calc_angle(points[0], points[1], points[2])
                print(f"  ✔  Angle = {angle_result:.3f}°")
            refresh()

    elif mode == MODE_CROP:
        if event == cv2.EVENT_LBUTTONDOWN:
            crop_start = (x, y); crop_end = (x, y); dragging = True
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            crop_end = (x, y); refresh()
        elif event == cv2.EVENT_LBUTTONUP and dragging:
            crop_end = (x, y); dragging = False; refresh()

    elif mode == MODE_PERSPECTIVE:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y)); refresh()


# =====================================================================
#  I/O
# =====================================================================

def set_image(img):
    global image_orig, undo_stack, points, crop_start, crop_end, angle_result
    image_orig = img; undo_stack = []
    points = []; crop_start = crop_end = None; angle_result = None
    refresh()


def load_from_file():
    if HAS_TK:
        root = Tk(); root.withdraw()
        path = filedialog.askopenfilename(
            title="Open image",
            filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),("All","*.*")])
        root.destroy()
        if not path: return False
    else:
        path = input("Image path: ").strip().strip('"')
    img = cv2.imread(path)
    if img is None:
        print(f"[!] Cannot read: {path}"); return False
    set_image(img); print(f"[+] Loaded: {path}"); return True



def save_result():
    if image_disp is None:
        print("[!] Nothing to save."); return
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"angle_result_{ts}.png"
    cv2.imwrite(fname, image_disp)
    print(f"[+] Saved → {fname}")
    if HAS_TK:
        root = Tk(); root.withdraw()
        info = os.path.abspath(fname)
        if angle_result is not None:
            info += f"\n\nAngle: {angle_result:.3f}°"
        messagebox.showinfo("Saved", f"Saved:\n{info}")
        root.destroy()


# =====================================================================
#  Splash
# =====================================================================

def show_splash():
    H, W = 480, 700
    s = np.zeros((H, W, 3), dtype=np.uint8)
    for i in range(H):
        val = int(10 + i * 0.045)
        s[i, :] = [val, val, int(val * 1.6)]

    rows = [
        (55,  "Angle Measurement Tool v2",           1.05, (0,220,255),  2),
        (92,  "Crop  &  Perspective Warp",            0.65, (140,200,230),1),
        (145, "L  -  Load image from file",           0.65, (200,200,200),1),
        (196, "A  -  Angle measurement mode",         0.62, (0,220,255),  1),
        (237, "X  -  Crop mode (drag to select)",     0.62, (0,180,255),  1),
        (278, "P  -  Perspective warp (4 corners)",   0.62, (255,130,50), 1),
        (330, "U  -  Undo last transform",            0.60, (140,220,140),1),
        (370, "S  -  Save annotated result",          0.60, (140,220,140),1),
        (435, "Press  L  to begin",                   0.75, (80,220,80),  2),
    ]
    for y, text, sc, col, th in rows:
        (tw, _), _ = cv2.getTextSize(text, FONT, sc, th)
        cv2.putText(s, text, ((W-tw)//2, y), FONT, sc, col, th, cv2.LINE_AA)
    cv2.imshow(WINDOW, s)


# =====================================================================
#  Main
# =====================================================================

def main():
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, mouse_cb)
    show_splash()

    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
        if img is not None:
            set_image(img)

    print(__doc__)
    print("=" * 55)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (ord('q'), 27):   break
        elif key == 13:             confirm_transform()
        elif key == ord('r'):       reset_selection()
        elif key == ord('u'):       undo()
        elif key == ord('a'):       switch_mode(MODE_ANGLE)
        elif key == ord('x'):       switch_mode(MODE_CROP)
        elif key == ord('p'):       switch_mode(MODE_PERSPECTIVE)
        elif key == ord('l'):       load_from_file()
        elif key == ord('s'):       save_result()

        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()
    print("[*] Closed.")


if __name__ == "__main__":
    main()