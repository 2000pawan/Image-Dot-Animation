"""Dot rendering engine (NumPy vectorised, handles 200k+ dots)."""
import cv2
import imageio_ffmpeg
import numpy as np

EFFECTS = ["swirl", "scatter", "rain", "burst"]


class DotAnimation:
    def __init__(self, rgb, dots=30_000, dot_size=1.0, brightness=1.1,
                 effect="swirl", seed=1):
        rng = np.random.default_rng(seed)
        h, w = rgb.shape[:2]
        # About 35% of big cells are split into 4 small dots: total = 2.05 x cells
        cells = dots / 2.05
        cols = max(2, int(round(np.sqrt(cells * w / h))))
        rows = max(2, int(round(cells / cols)))
        p = int(np.clip(round(1440 / max(cols, rows)), 8, 24)) // 2 * 2   # big dot spacing
        self.w, self.h = cols * p, rows * p
        self.effect = effect

        # Gentle sharpening keeps eyes, hair and edges crisp
        photo = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(photo, (0, 0), p / 4)
        photo = cv2.addWeighted(photo, 1.5, soft, -0.5, 0)

        # Dim soft copy that shows between the dots once they have landed
        self.backdrop = cv2.convertScaleAbs(cv2.GaussianBlur(photo, (0, 0), p / 3),
                                            alpha=0.4)

        # Find the most detailed cells
        gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
        edges = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        detail = cv2.resize(edges, (cols, rows), interpolation=cv2.INTER_AREA)
        split = detail > max(np.quantile(detail, 0.65), 20)

        def layer(mask, step):
            """Dot centres and colours for the chosen cells of a grid."""
            grid = cv2.resize(photo, (self.w // step, self.h // step),
                              interpolation=cv2.INTER_AREA)
            gy, gx = np.nonzero(mask)
            xy = (np.column_stack([gx, gy]) + 0.5) * step
            xy += rng.uniform(-0.08, 0.08, xy.shape) * step       # slightly hand-placed
            return xy.astype(np.float32), grid[gy, gx]

        fine = np.repeat(np.repeat(split, 2, axis=0), 2, axis=1)
        layers = [(*layer(~split, p), p), (*layer(fine, p // 2), p // 2)]
        self.target = np.vstack([xy for xy, _, _ in layers])
        self.count = len(self.target)

        # Round, smooth-edged dots: shade each pixel by how much the dot covers it
        self.stamps = []
        first = 0
        for xy, colors, step in layers:
            index = np.arange(first, first + len(xy))
            first += len(xy)
            colors = np.clip(colors * brightness, 0, 255)
            side = step + 4
            sub = (np.arange(side * 8) + 0.5) / 8 - side / 2
            inside = np.hypot(*np.meshgrid(sub, sub)) <= step * dot_size / 2
            cover = inside.reshape(side, 8, side, 8).mean(axis=(1, 3))
            levels = np.round(cover * 4) / 4
            for level in np.unique(levels[levels > 0]):
                offsets = [(x - side // 2, y - side // 2)
                           for y, x in zip(*np.nonzero(levels == level))]
                self.stamps.append((level, index, offsets, colors.astype(np.uint8)))
        self.stamps.sort(key=lambda item: item[0])     # faint edges first

        n = self.count
        self.centre = np.array([self.w / 2, self.h / 2], np.float32)
        if effect == "rain":
            start = self.target.copy()
            start[:, 1] = rng.uniform(-self.h, 0, n)
        elif effect == "burst":
            start = self.centre + rng.normal(0, 4, (n, 2))
        else:
            start = rng.uniform([-0.2 * self.w, -0.2 * self.h],
                                [1.2 * self.w, 1.2 * self.h], (n, 2))
        self.start = start.astype(np.float32)
        self.delay = (0.3 * self.target[:, 1] / self.h + 0.15 * rng.random(n)).astype(np.float32)
        self.travel = 1 - self.delay.max()

    def positions(self, t):
        p = np.clip((t - self.delay) / self.travel, 0, 1)
        ease = 1 - (1 - p) ** 3
        pos = self.start + (self.target - self.start) * ease[:, None]
        if self.effect in ("swirl", "burst"):
            turns = 2.5 if self.effect == "swirl" else 1.0
            angle = (1 - ease) ** 2 * turns * np.pi
            c, s = np.cos(angle), np.sin(angle)
            d = pos - self.centre
            pos = self.centre + np.column_stack([d[:, 0] * c - d[:, 1] * s,
                                                 d[:, 0] * s + d[:, 1] * c])
        return pos

    def frame(self, t):
        # The backdrop fades in while the last dots arrive
        fade = float(np.clip((t - 0.6) / 0.4, 0, 1))
        frame = cv2.convertScaleAbs(self.backdrop, alpha=fade)
        pos = self.positions(t)
        x = np.floor(pos[:, 0]).astype(np.int32)
        y = np.floor(pos[:, 1]).astype(np.int32)
        for level, index, offsets, colors in self.stamps:
            sx, sy = x[index], y[index]
            for dx, dy in offsets:
                px, py = sx + dx, sy + dy
                ok = (px >= 0) & (px < self.w) & (py >= 0) & (py < self.h)
                px, py, color = px[ok], py[ok], colors[ok]
                if level < 1:           # blend soft edges with what is underneath
                    color = (color * level + frame[py, px] * (1 - level)).astype(np.uint8)
                frame[py, px] = color
        return frame

    def save_video(self, path, seconds=6, hold=2, fps=30, progress=None):
        """Write an H.264 MP4, which plays in every browser."""
        writer = imageio_ffmpeg.write_frames(
            path, (self.w, self.h), fps=fps, codec="libx264", quality=None,
            macro_block_size=2,
            output_params=["-crf", "18", "-preset", "veryfast", "-movflags", "+faststart"])
        writer.send(None)
        total = max(2, int(seconds * fps))
        try:
            for i in range(total):
                frame = self.frame(i / (total - 1))
                writer.send(frame)
                if progress:
                    progress((i + 1) / total)
            for _ in range(int(hold * fps)):
                writer.send(frame)
        finally:
            writer.close()
