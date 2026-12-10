#!/usr/bin/env python3
"""iPhone icon mosaic generator: screenshot-derived icon boxes and interactive preview."""
import json
import math
import zipfile
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


IMAGE_FILETYPES = [
    ('Images', '*.png *.jpg *.jpeg *.webp *.heic *.heif *.avif *.bmp *.tif *.tiff'),
    ('All files', '*.*'),
]


def open_image(path):
    try:
        return Image.open(path).convert('RGB')
    except Exception as exc:
        raise ValueError(f'画像を開けません: {exc}') from exc


def scale_for_cover(img, size, zoom=100):
    w, h = size
    ratio = max(w / img.width, h / img.height) * (zoom / 100)
    return img.resize((round(img.width * ratio), round(img.height * ratio)), Image.Resampling.LANCZOS)


def place_scaled_image(new, size, offset_x=0, offset_y=0):
    """Pan an already scaled image onto a wallpaper-sized canvas."""
    w, h = size
    # Positive offsets move the image right/down. At less than 100%, blank
    # areas remain black so the user can deliberately use a smaller image.
    out = Image.new('RGB', size, 'black')
    x = round((w - new.width) / 2 + offset_x)
    y = round((h - new.height) / 2 + offset_y)
    out.paste(new, (x, y))
    return out


def cover(img, size, zoom=100, offset_x=0, offset_y=0):
    """Scale and pan img onto a wallpaper-sized canvas."""
    return place_scaled_image(scale_for_cover(img, size, zoom), size, offset_x, offset_y)


def cluster(values, threshold):
    groups = []
    for v in sorted(values):
        if not groups or v - np.mean(groups[-1]) > threshold:
            groups.append([v])
        else:
            groups[-1].append(v)
    return [float(np.median(g)) for g in groups]


def detect_icons(img, include_dock=True, fill_empty=True, grid_rows=0):
    """Contour candidates -> regular 4-column row lattice; avoid assuming pixel coordinates."""
    a = np.asarray(img.convert('RGB'))
    h, w = a.shape[:2]
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 25, 90)
    # Close weak rounded-square outlines.
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        s = (cw + ch) / 2
        if not (.105 * w < s < .27 * w):
            continue
        if abs(cw - ch) > .17 * s or y + ch / 2 < .05 * h:
            continue
        # A rounded square fills most of its bounding box; circular wallpaper
        # details do not. This rejects the emoji faces in busy wallpapers.
        if cv2.contourArea(c) / max(1, cw * ch) < .82:
            continue
        candidates.append((x + cw / 2, y + ch / 2, s))
    if len(candidates) < 2:
        raise ValueError('アイコン候補が不足しています。背景を単色にして再撮影するか、手動補正してください。')
    # Group near-identical contour centers; many internal contours per icon.
    groups = []
    for cx, cy, size in sorted(candidates, key=lambda v: -v[2]):
        match = next((g for g in groups if math.hypot(cx-g[0][0], cy-g[0][1]) < .04*w), None)
        if match is None:
            groups.append([(cx, cy, size)])
        else:
            match.append((cx, cy, size))
    centers = [(float(np.median([v[0] for v in g])), float(np.median([v[1] for v in g])), max(v[2] for v in g)) for g in groups]
    # Keep only actual detected icon centres. Empty home-screen cells are not
    # generated as masks. The dock is identified by its lower-screen position.
    typical_size = float(np.median([p[2] for p in centers]))
    centers = [p for p in centers if abs(p[2] - typical_size) <= typical_size * .30]
    main_centers = [p for p in centers if p[1] < .75 * h]
    dock_centers = [p for p in centers if p[1] >= .75 * h] if include_dock else []
    row_positions = cluster([p[1] for p in main_centers], .045 * h)
    boxes = []
    if fill_empty and row_positions:
        all_xs = sorted(cluster([p[0] for p in main_centers], .055 * w))
        x_gaps = np.diff(all_xs)
        x_step = float(np.min(x_gaps)) if len(x_gaps) else typical_size * 1.15
        left_x = all_xs[0]
        if len(row_positions) >= 2:
            y_step = float(np.median(np.diff(row_positions)))
        else:
            y_step = typical_size * 1.15
        row_total = grid_rows if grid_rows > 0 else len(row_positions)
        top_y = row_positions[0]
        for ri in range(row_total):
            for ci in range(4):
                cx = left_x + ci * x_step
                cy = top_y + ri * y_step
                occupied = any(math.hypot(p[0] - cx, p[1] - cy) < typical_size * .35
                               for p in main_centers)
                boxes.append(dict(name=f'row{ri + 1}_col{ci + 1}',
                                  x=round(cx - typical_size / 2), y=round(cy - typical_size / 2),
                                  size=round(typical_size), empty=not occupied))
    else:
        for ri, y in enumerate(row_positions, 1):
            row_icons = sorted((p for p in main_centers if abs(p[1] - y) < .045 * h), key=lambda p: p[0])
            for ci, (cx, cy, side) in enumerate(row_icons, 1):
                boxes.append(dict(name=f'row{ri}_col{ci}', x=round(cx-side/2), y=round(cy-side/2), size=round(side)))
    for ci, (cx, cy, side) in enumerate(sorted(dock_centers, key=lambda p: p[0]), 1):
        boxes.append(dict(name=f'dock_{ci}', x=round(cx-side/2), y=round(cy-side/2), size=round(side)))
    if not boxes:
        raise ValueError('アイコン候補を検出できませんでした。')
    return boxes


def refine_icon_boxes(img, boxes):
    """Fit rounded icon outlines, then keep the result on a regular grid."""
    distance = icon_edge_distance(img)
    estimates = []
    for box in boxes:
        cx = box['x'] + box['size'] / 2
        cy = box['y'] + box['size'] / 2
        # Coarse search finds the icon's outer edge near the lattice position.
        limit = max(8, round(box['size'] * .16))
        best = (rounded_outline_score(distance, cx, cy, box['size']), cx, cy, box['size'])
        for side in range(round(box['size'] * .92), round(box['size'] * 1.09) + 1, max(2, round(box['size'] * .04))):
            for dx in range(-limit, limit + 1, 4):
                for dy in range(-limit, limit + 1, 4):
                    score = rounded_outline_score(distance, cx + dx, cy + dy, side)
                    if score < best[0]:
                        best = (score, cx + dx, cy + dy, side)
        # A small, one-pixel search removes the coarse-grid rounding error.
        _, coarse_x, coarse_y, coarse_side = best
        for side in range(max(8, coarse_side - 2), coarse_side + 3):
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    score = rounded_outline_score(distance, coarse_x + dx, coarse_y + dy, side)
                    if score < best[0]:
                        best = (score, coarse_x + dx, coarse_y + dy, side)
        estimates.append((box, *best))

    # Individual icons may have weak edges, so use the median estimate for
    # each physical column and row instead of letting one icon distort a box.
    column_x, row_y = {}, {}
    for box, _, cx, cy, _ in estimates:
        col = int(''.join(ch for ch in box['name'].rsplit('_', 1)[-1] if ch.isdigit()))
        row = 'dock' if box['name'].startswith('dock_') else box['name'].split('_')[0]
        grid = 'dock' if row == 'dock' else 'main'
        column_x.setdefault((grid, col), []).append(cx)
        row_y.setdefault(row, []).append(cy)
    column_x = {k: float(np.median(v)) for k, v in column_x.items()}
    row_y = {k: float(np.median(v)) for k, v in row_y.items()}
    side = int(round(np.median([estimate[4] for estimate in estimates])))
    refined = []
    for box, _, _, _, _ in estimates:
        col = int(''.join(ch for ch in box['name'].rsplit('_', 1)[-1] if ch.isdigit()))
        row = 'dock' if box['name'].startswith('dock_') else box['name'].split('_')[0]
        grid = 'dock' if row == 'dock' else 'main'
        refined.append(dict(box, x=round(column_x[(grid, col)] - side / 2),
                            y=round(row_y[row] - side / 2), size=side))
    return refined


def icon_edge_distance(img):
    a = np.asarray(img.convert('RGB'))
    edges = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 25, 90)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)


def rounded_outline_score(distance, cx, cy, side):
    """Mean distance in pixels from an iOS-style rounded outline to an edge."""
    radius = .22
    points = []
    line = np.linspace(-.5 + radius, .5 - radius, 10)
    points.extend((v, -.5) for v in line)
    points.extend((v, .5) for v in line)
    points.extend((-.5, v) for v in line)
    points.extend((.5, v) for v in line)
    for base_x, base_y, start in ((-.5 + radius, -.5 + radius, math.pi),
                                  (.5 - radius, -.5 + radius, -math.pi / 2),
                                  (.5 - radius, .5 - radius, 0),
                                  (-.5 + radius, .5 - radius, math.pi / 2)):
        for angle in np.linspace(start, start + math.pi / 2, 7):
            points.append((base_x + radius * math.cos(angle), base_y + radius * math.sin(angle)))
    coords = np.asarray(points)
    xs = np.clip(np.rint(cx + coords[:, 0] * side).astype(int), 0, distance.shape[1] - 1)
    ys = np.clip(np.rint(cy + coords[:, 1] * side).astype(int), 0, distance.shape[0] - 1)
    return float(np.mean(distance[ys, xs]))


def verify_icon_boxes(img, boxes):
    """Require the complete rounded outline to be close to a real image edge."""
    distance = icon_edge_distance(img)
    return [rounded_outline_score(distance, b['x'] + b['size'] / 2,
                                  b['y'] + b['size'] / 2, b['size']) <= 2.5
            for b in boxes]


CORNER_RADIUS_FRACTION = .22


def mask_image(size, boxes):
    scale = 3
    w, h = size
    m = Image.new('L', (w*scale, h*scale), 0)
    d = ImageDraw.Draw(m)
    for b in boxes:
        x, y, s = b['x']*scale, b['y']*scale, b['size']*scale
        d.rounded_rectangle((x, y, x+s-1, y+s-1), radius=round(s*CORNER_RADIUS_FRACTION), fill=255)
    return m.resize((w, h), Image.Resampling.LANCZOS)


OVERLAY_FRACTION = 0.15
OVERLAY_MARGIN = 0.03
IMAGE_DRAG_SPEED = 2.0
IMAGE_KEYBOARD_STEP = 5
IMAGE_KEYBOARD_SPEED = 4
KEYBOARD_TICK_MS = 30


def remove_notification_badge(icon):
    """Remove a red notification badge from the upper-right of an icon crop."""
    rgb = np.asarray(icon.convert('RGB'))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168))
           & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 100)).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(red, 8)
    badge = np.zeros(red.shape, np.uint8)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        cx, cy = centers[label]
        if (area >= max(4, icon.width * icon.height * .001)
                and cx >= icon.width * .55 and cy <= icon.height * .38):
            badge[labels == label] = 255
    if not np.any(badge):
        return icon.convert('RGB')
    # Cover the white badge numerals as well as the red circle before inpainting.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (max(3, round(icon.width * .07)) | 1,) * 2)
    badge = cv2.dilate(badge, kernel)
    cleaned = cv2.inpaint(rgb, badge, max(2, round(icon.width * .035)), cv2.INPAINT_TELEA)
    return Image.fromarray(cleaned, 'RGB')


def overlay_original_icon(base, screenshot, box, output_size=None):
    """Overlay the original screenshot icon at top-left, 15% of the final icon width."""
    x, y, side = (int(box[k]) for k in ('x', 'y', 'size'))
    if output_size is None:
        output_size = base.size[0]
    original = remove_notification_badge(screenshot.crop((x, y, x + side, y + side))).convert('RGBA')
    width = max(1, round(output_size * OVERLAY_FRACTION))
    margin = round(output_size * OVERLAY_MARGIN)
    original = original.resize((width, width), Image.Resampling.LANCZOS)
    # Mask out square corners so the screenshot's background cannot show around the badge.
    alpha = Image.new('L', (width * 4, width * 4), 0)
    ImageDraw.Draw(alpha).rounded_rectangle(
        (0, 0, width * 4 - 1, width * 4 - 1),
        radius=round(width * 4 * .22), fill=255)
    original.putalpha(alpha.resize((width, width), Image.Resampling.LANCZOS))
    out = base.convert('RGBA')
    out.alpha_composite(original, (margin, margin))
    return out


def make_preview(inner, outer, screenshot, boxes, mask=None):
    if mask is None:
        mask = mask_image(screenshot.size, boxes)
    result = Image.composite(inner, outer, mask).convert('RGBA')
    for b in boxes:
        x, y, side = (int(b[k]) for k in ('x', 'y', 'size'))
        base = inner.crop((x, y, x + side, y + side))
        icon = base.convert('RGBA') if b.get('empty') else overlay_original_icon(base, screenshot, b, side)
        # Clip overlay to iOS-style icon shape in the preview.
        local_mask = Image.new('L', (side * 3, side * 3), 0)
        ImageDraw.Draw(local_mask).rounded_rectangle(
            (0, 0, side * 3 - 1, side * 3 - 1),
            radius=round(side * 3 * CORNER_RADIUS_FRACTION), fill=255)
        icon.putalpha(local_mask.resize((side, side), Image.Resampling.LANCZOS))
        result.alpha_composite(icon, (x, y))
    return result.convert('RGB')


class App:
    def __init__(self, root):
        self.root = root
        root.title('iPhone アイコン自動マスク・プレビュー')
        root.geometry('1100x840')
        self.screen = None
        self.source = None
        self.outer_source = None
        self.boxes = []
        self.scale = 1
        self.offset = (0, 0)
        self.mode = tk.StringVar(value='preview')
        self.icon_size = tk.IntVar(value=0)
        self.image_zoom = tk.IntVar(value=100)
        self.image_x = tk.IntVar(value=0)
        self.image_y = tk.IntVar(value=0)
        self.include_dock = tk.BooleanVar(value=True)
        self.fill_empty = tk.BooleanVar(value=True)
        self.grid_rows = tk.IntVar(value=0)
        self.image_zoom_label = tk.StringVar(value='100%')
        self._scaled_image_cache = {}
        self._mask_cache = None
        self._mask_cache_key = None
        self.status = tk.StringVar(value='スクリーンショットと適用画像を読み込んでください。')
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill='x')
        ttk.Button(bar, text='① スクショを開く', command=self.open_screen).pack(side='left', padx=3)
        ttk.Button(bar, text='② マスク内画像を開く', command=self.open_source).pack(side='left', padx=3)
        ttk.Button(bar, text='③ 外側画像を開く', command=self.open_outer).pack(side='left', padx=3)
        ttk.Button(bar, text='自動再検出', command=self.autodetect).pack(side='left', padx=3)
        ttk.Checkbutton(bar, text='ドックを含める', variable=self.include_dock,
                        command=self.autodetect).pack(side='left', padx=8)
        ttk.Checkbutton(bar, text='空きマスを補完', variable=self.fill_empty,
                        command=self.autodetect).pack(side='left', padx=3)
        ttk.Label(bar, text='補完行数').pack(side='left', padx=(8, 2))
        ttk.Spinbox(bar, from_=0, to=8, width=3, textvariable=self.grid_rows,
                    command=self.autodetect).pack(side='left')
        ttk.Label(bar, text='（0=検出行）').pack(side='left')
        ttk.Button(bar, text='ZIPに出力', command=self.export).pack(side='left', padx=3)
        options = ttk.Frame(root, padding=(8, 0))
        options.pack(fill='x')
        for title, val in [('合成プレビュー', 'preview'), ('検出位置', 'detect'), ('マスク', 'mask')]:
            ttk.Radiobutton(options, text=title, value=val, variable=self.mode, command=self.refresh).pack(side='left', padx=6)
        image_options = ttk.Frame(root, padding=(8, 2))
        image_options.pack(fill='x')
        ttk.Label(image_options, text='適用画像の調整').pack(side='left', padx=(0, 8))
        ttk.Label(image_options, text='拡大').pack(side='left')
        ttk.Scale(image_options, from_=50, to=300, variable=self.image_zoom,
                  command=lambda _: self.image_adjusted(), length=120).pack(side='left', padx=(4, 2))
        ttk.Label(image_options, textvariable=self.image_zoom_label, width=4).pack(side='left', padx=(0, 8))
        ttk.Label(image_options, text='横移動').pack(side='left')
        self.x_scale = ttk.Scale(image_options, from_=-500, to=500, variable=self.image_x,
                                 command=lambda _: self.refresh(), length=120)
        self.x_scale.pack(side='left', padx=(4, 10))
        ttk.Label(image_options, text='縦移動').pack(side='left')
        self.y_scale = ttk.Scale(image_options, from_=-500, to=500, variable=self.image_y,
                                 command=lambda _: self.refresh(), length=120)
        self.y_scale.pack(side='left', padx=(4, 10))
        ttk.Button(image_options, text='位置を戻す', command=self.reset_image_adjustment).pack(side='left')
        ttk.Label(root, text='合成プレビューでは画像をドラッグまたは矢印キーで移動。検出位置では枠をドラッグ／矢印キーで移動、Deleteで削除、ダブルクリックで枠追加。', padding=(10, 6)).pack(fill='x')
        self.canvas = tk.Canvas(root, bg='#252525', highlightthickness=0, takefocus=1)
        self.canvas.pack(fill='both', expand=True, padx=10, pady=5)
        self.canvas.bind('<Configure>', lambda _: self.refresh())
        self.canvas.bind('<Button-1>', self.select)
        self.canvas.bind('<B1-Motion>', self.drag_image)
        self.canvas.bind('<ButtonRelease-1>', lambda _: setattr(self, 'drag_point', None))
        self.canvas.bind('<MouseWheel>', self.zoom_image)
        self.canvas.bind('<FocusOut>', lambda _: self.stop_keyboard_motion())
        self.canvas.bind('<Double-Button-1>', self.add)
        self.root.bind('<KeyPress>', self.key_down)
        self.root.bind('<KeyRelease>', self.key_up)
        self.selected = None
        self.drag_point = None
        self.pressed_arrows = set()
        self.keyboard_motion_job = None
        self.box_checks = None
        ttk.Label(root, textvariable=self.status, padding=8).pack(fill='x')

    def open_screen(self):
        path = filedialog.askopenfilename(filetypes=IMAGE_FILETYPES)
        if not path: return
        try:
            self.screen = open_image(path)
        except ValueError as exc:
            messagebox.showerror('画像を開く', str(exc))
            return
        self.x_scale.configure(from_=-self.screen.width, to=self.screen.width)
        self.y_scale.configure(from_=-self.screen.height, to=self.screen.height)
        self.autodetect()

    def open_source(self):
        path = filedialog.askopenfilename(filetypes=IMAGE_FILETYPES)
        if not path: return
        try:
            self.source = open_image(path)
        except ValueError as exc:
            messagebox.showerror('画像を開く', str(exc))
            return
        self._scaled_image_cache.clear()
        self.refresh()

    def open_outer(self):
        path = filedialog.askopenfilename(filetypes=IMAGE_FILETYPES)
        if not path: return
        try:
            self.outer_source = open_image(path)
        except ValueError as exc:
            messagebox.showerror('画像を開く', str(exc))
            return
        self.refresh()

    def wallpaper(self):
        """Return the current panned wallpaper without resizing on every drag."""
        key = (id(self.source), self.screen.size, self.image_zoom.get())
        if key not in self._scaled_image_cache:
            self._scaled_image_cache[key] = scale_for_cover(self.source, self.screen.size, self.image_zoom.get())
        return place_scaled_image(self._scaled_image_cache[key], self.screen.size,
                                  self.image_x.get(), self.image_y.get())

    def outer_wallpaper(self):
        if self.outer_source is None:
            return self.screen.copy()
        key = (id(self.outer_source), self.screen.size, 100)
        if key not in self._scaled_image_cache:
            self._scaled_image_cache[key] = scale_for_cover(self.outer_source, self.screen.size)
        return place_scaled_image(self._scaled_image_cache[key], self.screen.size)

    def icon_mask(self):
        key = (self.screen.size, tuple((b['x'], b['y'], b['size']) for b in self.boxes))
        if key != self._mask_cache_key:
            self._mask_cache = mask_image(self.screen.size, self.boxes)
            self._mask_cache_key = key
        return self._mask_cache

    def reset_image_adjustment(self):
        self.image_zoom.set(100)
        self.image_x.set(0)
        self.image_y.set(0)
        self.refresh()

    def image_adjusted(self):
        self.image_zoom_label.set(f'{self.image_zoom.get()}%')
        self.refresh()

    def zoom_image(self, event):
        if self.mode.get() != 'preview' or self.source is None:
            return
        step = 5 if event.delta > 0 else -5
        self.image_zoom.set(max(50, min(300, self.image_zoom.get() + step)))
        self.image_adjusted()

    def autodetect(self):
        if self.screen is None: return
        try:
            self.boxes = detect_icons(self.screen, self.include_dock.get(),
                                      self.fill_empty.get(), self.grid_rows.get())
            self.icon_size.set(int(np.median([b['size'] for b in self.boxes])))
            self.status.set(f'自動検出: {len(self.boxes)}個。検出位置で確認してください。')
        except Exception as e:
            self.boxes = []
            self.status.set(f'検出失敗: {e}')
            messagebox.showwarning('自動検出', str(e))
        self.selected = None
        self.box_checks = None
        self.refresh()

    def verify_detection(self):
        if self.screen is None or not self.boxes:
            self.status.set('検証するスクリーンショットと検出枠がありません。')
            return
        self.box_checks = verify_icon_boxes(self.screen, self.boxes)
        matched = sum(self.box_checks)
        self.mode.set('detect')
        self.status.set(f'検証結果: {matched}/{len(self.boxes)} 枠が画像中のアイコン候補と一致。赤枠は要確認です。')
        self.refresh()

    def align_from_anchors(self):
        """Build regular and dock grids from user-positioned end anchors."""
        normal_rows = sorted({b['name'].split('_')[0] for b in self.boxes if b['name'].startswith('row')},
                             key=lambda name: int(name[3:]))
        by_name = {b['name']: b for b in self.boxes}
        if not normal_rows:
            self.status.set('通常アイコン行が見つかりません。')
            return
        required = (f'{normal_rows[0]}_col1', f'{normal_rows[0]}_col4', f'{normal_rows[-1]}_col1')
        if not all(name in by_name for name in required):
            self.status.set('端点の枠が不足しています。自動再検出してください。')
            return
        def center(box):
            return box['x'] + box['size'] / 2, box['y'] + box['size'] / 2
        (left_x, top_y), (right_x, _), (_, bottom_y) = (center(by_name[name]) for name in required)
        side = int(round(np.median([b['size'] for b in self.boxes])))
        normal_count = len(normal_rows)
        aligned = []
        for row_index, row_name in enumerate(normal_rows):
            cy = top_y + (bottom_y - top_y) * row_index / max(1, normal_count - 1)
            for col in range(1, 5):
                cx = left_x + (right_x - left_x) * (col - 1) / 3
                aligned.append(dict(name=f'{row_name}_col{col}', x=round(cx - side / 2),
                                    y=round(cy - side / 2), size=side))
        if self.include_dock.get() and 'dock_1' in by_name and 'dock_4' in by_name:
            (dock_left, dock_y1), (dock_right, dock_y2) = center(by_name['dock_1']), center(by_name['dock_4'])
            dock_y = (dock_y1 + dock_y2) / 2
            for col in range(1, 5):
                cx = dock_left + (dock_right - dock_left) * (col - 1) / 3
                aligned.append(dict(name=f'dock_{col}', x=round(cx - side / 2),
                                    y=round(dock_y - side / 2), size=side))
        self.boxes = aligned
        self.selected = None
        self.box_checks = None
        self.status.set(f'端点から {len(self.boxes)} 個の枠を整列しました。')
        self.refresh()

    def apply_size(self):
        try: new = int(self.icon_size.get())
        except Exception: return
        if new < 8 or self.screen is None or new > self.screen.width//2: return
        for b in self.boxes:
            center = (b['x']+b['size']/2, b['y']+b['size']/2)
            b.update(x=round(center[0]-new/2), y=round(center[1]-new/2), size=new)
        self.refresh()

    def coords(self, event):
        ox, oy = self.offset
        return ((event.x-ox)/self.scale, (event.y-oy)/self.scale)

    def select(self, event):
        if self.mode.get() == 'preview' and self.source is not None:
            self.canvas.focus_set()
            self.drag_point = (event.x, event.y)
            self.status.set('ドラッグで適用画像の位置を調整できます。')
            return
        if self.mode.get() != 'detect' or not self.boxes: return
        x, y = self.coords(event)
        self.selected = min(range(len(self.boxes)), key=lambda i: math.hypot(x-(self.boxes[i]['x']+self.boxes[i]['size']/2), y-(self.boxes[i]['y']+self.boxes[i]['size']/2)))
        self.canvas.focus_set()
        self.drag_point = (event.x, event.y)
        self.status.set(f'選択: {self.boxes[self.selected]["name"]} / ドラッグまたは矢印キーで移動')
        self.refresh()

    def drag_image(self, event):
        if self.drag_point is None:
            return
        old_x, old_y = self.drag_point
        if self.mode.get() == 'detect' and self.selected is not None:
            dx = round((event.x - old_x) / self.scale)
            dy = round((event.y - old_y) / self.scale)
            if dx or dy:
                self.boxes[self.selected]['x'] += dx
                self.boxes[self.selected]['y'] += dy
                self.refresh()
            self.drag_point = (event.x, event.y)
            return
        if self.mode.get() != 'preview' or self.source is None:
            return
        limit_x, limit_y = self.screen.size
        self.image_x.set(max(-limit_x, min(limit_x, round(self.image_x.get() + (event.x - old_x) / self.scale * IMAGE_DRAG_SPEED))))
        self.image_y.set(max(-limit_y, min(limit_y, round(self.image_y.get() + (event.y - old_y) / self.scale * IMAGE_DRAG_SPEED))))
        self.drag_point = (event.x, event.y)
        self.refresh()

    def add(self, event):
        if self.mode.get() != 'detect' or self.screen is None: return
        x, y = self.coords(event)
        s = int(self.icon_size.get()) or round(self.screen.width*.19)
        self.boxes.append(dict(name=f'custom_{len(self.boxes)+1}', x=round(x-s/2), y=round(y-s/2), size=s))
        self.selected = len(self.boxes)-1
        self.canvas.focus_set()
        self.refresh()

    def key_down(self, event):
        if event.keysym in ('Up', 'Down', 'Left', 'Right') and self.mode.get() == 'preview' and self.source is not None:
            self.pressed_arrows.add(event.keysym)
            if self.keyboard_motion_job is None:
                self.move_image_with_keys()
            return 'break'
        self.key(event)

    def key_up(self, event):
        self.pressed_arrows.discard(event.keysym)

    def stop_keyboard_motion(self):
        self.pressed_arrows.clear()
        if self.keyboard_motion_job is not None:
            self.root.after_cancel(self.keyboard_motion_job)
            self.keyboard_motion_job = None

    def move_image_with_keys(self):
        directions = {'Up': (0, -1), 'Down': (0, 1), 'Left': (-1, 0), 'Right': (1, 0)}
        dx = sum(directions[key][0] for key in self.pressed_arrows)
        dy = sum(directions[key][1] for key in self.pressed_arrows)
        if not (dx or dy) or self.mode.get() != 'preview' or self.source is None:
            self.keyboard_motion_job = None
            return
        if dx:
            self.image_x.set(self.image_x.get() + dx * IMAGE_KEYBOARD_SPEED)
        if dy:
            self.image_y.set(self.image_y.get() + dy * IMAGE_KEYBOARD_SPEED)
        self.refresh()
        self.keyboard_motion_job = self.root.after(KEYBOARD_TICK_MS, self.move_image_with_keys)

    def key(self, event):
        if event.keysym in ('Up', 'Down', 'Left', 'Right') and self.mode.get() == 'preview' and self.source is not None:
            dx, dy = {'Up': (0, -IMAGE_KEYBOARD_STEP), 'Down': (0, IMAGE_KEYBOARD_STEP),
                      'Left': (-IMAGE_KEYBOARD_STEP, 0), 'Right': (IMAGE_KEYBOARD_STEP, 0)}[event.keysym]
            self.image_x.set(self.image_x.get() + dx)
            self.image_y.set(self.image_y.get() + dy)
            self.refresh()
            return
        if self.mode.get() != 'detect' or self.selected is None or self.selected >= len(self.boxes): return
        if event.keysym == 'Delete':
            del self.boxes[self.selected]
            self.selected = None
        elif event.keysym in ('Up', 'Down', 'Left', 'Right'):
            dx, dy = {'Up': (0,-1), 'Down': (0,1), 'Left': (-1,0), 'Right': (1,0)}[event.keysym]
            self.boxes[self.selected]['x'] += dx
            self.boxes[self.selected]['y'] += dy
        else: return
        self.refresh()

    def compose(self):
        if self.screen is None: return None
        size = self.screen.size
        if self.mode.get() == 'detect':
            out = self.screen.copy()
            d = ImageDraw.Draw(out)
            for i, b in enumerate(self.boxes):
                x, y, s = b['x'], b['y'], b['size']
                if self.box_checks is not None and i < len(self.box_checks) and not self.box_checks[i]:
                    color = '#ff4040'
                else:
                    color = 'yellow' if i == self.selected else '#00ff88'
                d.rounded_rectangle((x,y,x+s,y+s), radius=round(s*CORNER_RADIUS_FRACTION), outline=color, width=max(2,round(size[0]/230)))
                d.text((x,y-14), b['name'], fill='white', stroke_width=1, stroke_fill='black')
            return out
        mask = self.icon_mask()
        if self.mode.get() == 'mask': return mask.convert('RGB')
        if self.source is None: return self.screen.copy()
        inner = self.wallpaper()
        outer = self.outer_wallpaper()
        return make_preview(inner, outer, self.screen, self.boxes, mask)

    def refresh(self):
        self.canvas.delete('all')
        im = self.compose()
        if im is None: return
        cw, ch = max(1,self.canvas.winfo_width()), max(1,self.canvas.winfo_height())
        self.scale = min((cw-20)/im.width, (ch-20)/im.height)
        sw, sh = round(im.width*self.scale), round(im.height*self.scale)
        self.offset = ((cw-sw)//2, (ch-sh)//2)
        shown = im.resize((sw, sh), Image.Resampling.LANCZOS)
        self.tkimg = ImageTk.PhotoImage(shown)
        self.canvas.create_image(*self.offset, anchor='nw', image=self.tkimg)

    def export(self):
        if self.screen is None or self.source is None or not self.boxes:
            messagebox.showerror('不足', 'スクリーンショット・適用画像・検出アイコンが必要です。')
            return
        path = filedialog.asksaveasfilename(defaultextension='.zip', initialfile='iphone_icon_package.zip', filetypes=[('ZIP','*.zip')])
        if not path: return
        wallpaper = self.wallpaper()
        outer = self.outer_wallpaper()
        mask = self.icon_mask()
        preview = make_preview(wallpaper, outer, self.screen, self.boxes, mask)
        def png(im):
            b = __import__('io').BytesIO()
            im.save(b, format='PNG')
            return b.getvalue()
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('wallpaper.png', png(wallpaper))
            z.writestr('outer.png', png(outer))
            z.writestr('mask.png', png(mask))
            z.writestr('preview.png', png(preview))
            z.writestr('layout.json', json.dumps({'screen_size': self.screen.size, 'corner_radius_fraction': CORNER_RADIUS_FRACTION, 'image_adjustment': {'zoom_percent': self.image_zoom.get(), 'offset_x': self.image_x.get(), 'offset_y': self.image_y.get()}, 'outer_image': 'outer.png' if self.outer_source is not None else 'screenshot', 'icons': self.boxes, 'original_icon_overlay': {'size_fraction': OVERLAY_FRACTION, 'position': 'top-left', 'margin_fraction': OVERLAY_MARGIN}}, indent=2, ensure_ascii=False))
            for b in self.boxes:
                if b.get('empty'):
                    continue
                x,y,s = b['x'],b['y'],b['size']
                # Full square; iOS performs rounded clipping. Padding out-of-bounds with wallpaper edge if needed.
                icon = wallpaper.crop((x,y,x+s,y+s)).resize((512,512), Image.Resampling.LANCZOS)
                icon = overlay_original_icon(icon, self.screen, b, 512)
                z.writestr(f'icons/{b["name"]}.png', png(icon))
        saved_icons = sum(not b.get('empty') for b in self.boxes)
        self.status.set(f'保存しました: {path} ({saved_icons}個のアイコン)')
        messagebox.showinfo('完了', f'{saved_icons}個のアイコンと壁紙・マスク・プレビューを保存しました。')


if __name__ == '__main__':
    root = tk.Tk()
    App(root)
    root.mainloop()
