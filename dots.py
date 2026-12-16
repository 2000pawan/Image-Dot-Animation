"""Dot rendering engine (NumPy vectorised, handles 200k+ dots)."""
import cv2
import imageio_ffmpeg
import numpy as np

EFFECTS = ["swirl", "scatter", "rain", "burst"]


class DotAnimation:
    def __init__(self, rgb, dots=12_000, pitch=10, dot_size=0.9, brightness=1.3,
                 effect="swirl", seed=1):
        rng = np.random.default_rng(seed)
        h, w = rgb.shape[:2]
        cols = max(2, int(round(np.sqrt(dots * w / h))))
        rows = max(2, int(round(dots / cols)))
        # Whole pixels per dot keeps every dot identical (no moire lines).
        # Very large grids use a smaller pitch so the video stays manageable.
        longest = max(cols, rows)
        p = max(3, min(pitch, 2560 // longest), 1080 // longest)   # at least ~1080 px
        self.w, self.h = cols * p // 2 * 2, rows * p // 2 * 2   # even sizes for video
        self.pitch = p
        self.effect = effect

        gx, gy = np.meshgrid(np.arange(cols), np.arange(rows))
        self.target = (np.column_stack([gx.ravel(), gy.ravel()]) * p + p / 2).astype(np.float32)
        # Shift every other row so it reads as dot art, not as square pixels
        self.target[:, 0] += np.where(gy.ravel() % 2, p / 4, -p / 4)
        self.count = len(self.target)

        small = cv2.resize(rgb, (cols, rows), interpolation=cv2.INTER_AREA)
        # Boost colours to make up for the black gaps between dots
        self.colors = np.clip(small.reshape(-1, 3) * brightness, 0, 255).astype(np.uint8)

        # Halftone look: bright areas get big dots, dark areas get small ones
        light = self.colors @ np.array([0.299, 0.587, 0.114]) / 255
        sizes = np.round((0.5 + 0.5 * light ** 0.6) * 8) / 8

        # Round, smooth-edged dots: shade each pixel by how much the dot covers it
        sub = (np.arange(p * 8) + 0.5) / 8 - p / 2
        dist = np.hypot(*np.meshgrid(sub, sub))
        self.stamps = []
        for size in np.unique(sizes):
            index = np.nonzero(sizes == size)[0]
            inside = dist <= p * dot_size * size / 2
            cover = inside.reshape(p, 8, p, 8).mean(axis=(1, 3))
            levels = np.round(cover * 4) / 4
            for level in np.unique(levels[levels > 0]):
                shade = (self.colors[index] * level).astype(np.uint8)
                offsets = [(x, y) for y, x in zip(*np.nonzero(levels == level))]
                self.stamps.append((level, index, offsets, shade))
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
        frame = np.zeros((self.h, self.w, 3), np.uint8)
        pos = self.positions(t)
        # top-left corner of each dot
        x = np.floor(pos[:, 0] - self.pitch / 2 + 0.5).astype(np.int32)
        y = np.floor(pos[:, 1] - self.pitch / 2 + 0.5).astype(np.int32)
        for _, index, offsets, shade in self.stamps:
            sx, sy = x[index], y[index]
            for dx, dy in offsets:
                px, py = sx + dx, sy + dy
                ok = (px >= 0) & (px < self.w) & (py >= 0) & (py < self.h)
                frame[py[ok], px[ok]] = shade[ok]
        return frame

    def save_video(self, path, seconds=6, hold=2, fps=30, progress=None):
        """Write an H.264 MP4, which plays in every browser."""
        writer = imageio_ffmpeg.write_frames(
            path, (self.w, self.h), fps=fps, codec="libx264", quality=None,
            macro_block_size=2,
            output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"])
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
