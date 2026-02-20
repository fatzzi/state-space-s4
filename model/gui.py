"""
Interactive Galaxy Explorer GUI

Browse validation samples and see model predictions in real time.

Controls
--------
- LEFT/RIGHT: previous/next sample
- R: random sample
- M: toggle magma colormap
- Q: quit
"""

import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pygame
import numpy as np
import torch
import matplotlib.pyplot as plt


class GalaxyExplorerGUI:
    def __init__(self, model, x_val, y_val, device):
        self.model = model
        self.x_val = x_val
        self.y_val = y_val
        self.device = device

        self.current_idx = 0
        self.num_samples = len(x_val)
        self.predictions = np.zeros(4, dtype=np.float32)

        self.use_magma = False

        pygame.init()
        self.WIDTH, self.HEIGHT = 1000, 600
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("S4 GALAXY EXPLORER")

        self.CANVAS_SIZE = 448
        self.class_labels = ["Smooth Round", "Smooth Cigar", "Edge-on Disk", "Unbarred Spiral"]

        self.COLOR_BG = (5, 5, 8)
        self.COLOR_ACCENT = (255, 160, 60)
        self.COLOR_SUCCESS = (0, 255, 120)
        self.COLOR_FAILURE = (255, 50, 50)

        self.font = pygame.font.SysFont("monospace", 15)
        self.big_font = pygame.font.SysFont("monospace", 22, bold=True)

        self.cmap = plt.get_cmap("magma")
        self.update_sample(0)

    # ---------- helpers ----------

    @staticmethod
    def _to_numpy_cpu(t):
        """Torch tensor -> numpy on CPU safely."""
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    @staticmethod
    def _to_hwc(raw_img):
        """
        Accepts raw image as numpy in any of these:
          - (C,H,W) where C=1 or 3
          - (H,W,C) where C=1 or 3
          - (H,W)
        Returns:
          - hwc float array (H,W,C) with C=1 or 3
        """
        arr = np.asarray(raw_img)

        if arr.ndim == 2:
            # (H,W) -> (H,W,1)
            return arr[:, :, None]

        if arr.ndim != 3:
            raise ValueError(f"Unexpected image ndim={arr.ndim}, shape={arr.shape}")

        # If CHW
        if arr.shape[0] in (1, 3) and arr.shape[1] == 64 and arr.shape[2] == 64:
            return arr.transpose(1, 2, 0)  # -> HWC

        # If already HWC
        if arr.shape[2] in (1, 3) and arr.shape[0] == 64 and arr.shape[1] == 64:
            return arr

        # Fallback heuristics: treat smallest dim as channels if it is 1 or 3
        if arr.shape[0] in (1, 3):
            return arr.transpose(1, 2, 0)
        if arr.shape[2] in (1, 3):
            return arr

        raise ValueError(f"Cannot interpret image shape as CHW or HWC: {arr.shape}")

    @staticmethod
    def _ensure_rgb_uint8(hwc):
        """
        Convert (H,W,1) or (H,W,3) float/uint into (H,W,3) uint8.
        Accepts either [0..1] floats or [0..255] uint8.
        """
        img = np.asarray(hwc)

        if img.ndim != 3:
            raise ValueError(f"Expected HWC, got shape={img.shape}")

        # If 1 channel -> replicate to 3
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)

        if img.shape[2] != 3:
            raise ValueError(f"Expected channels=3 after conversion, got shape={img.shape}")

        # Convert to uint8
        if img.dtype != np.uint8:
            # If values look like 0..1, scale up; otherwise clamp 0..255
            mx = float(np.max(img)) if img.size else 0.0
            if mx <= 1.0:
                img = np.clip(img, 0.0, 1.0)
                img = (img * 255.0).astype(np.uint8)
            else:
                img = np.clip(img, 0.0, 255.0).astype(np.uint8)

        return img

    # ---------- core ----------

    def update_sample(self, delta):
        self.current_idx = (self.current_idx + int(delta)) % self.num_samples
        self.model.eval()
        with torch.no_grad():
            img_tensor = self.x_val[self.current_idx].unsqueeze(0).to(self.device)
            probs = self.model(img_tensor)  # model returns softmax probs by default
            self.predictions = probs.squeeze().detach().cpu().numpy()

    def draw(self):
        self.screen.fill(self.COLOR_BG)

        # 1) Get raw image tensor -> numpy CPU
        raw_tensor = self.x_val[self.current_idx]
        raw_img = self._to_numpy_cpu(raw_tensor)  # could be (1,64,64) or (3,64,64)

        # 2) Convert to HWC
        hwc = self._to_hwc(raw_img)  # (64,64,1) or (64,64,3)

        # 3) Render either magma or normal RGB
        if self.use_magma:
            # Make grayscale for colormap
            if hwc.shape[2] == 3:
                gray = hwc.mean(axis=2)
            else:
                gray = hwc[:, :, 0]

            # Normalize gray to [0..1] for colormap if needed
            gmax = float(np.max(gray)) if gray.size else 1.0
            if gmax > 1.0:
                gray = np.clip(gray / 255.0, 0.0, 1.0)
            else:
                gray = np.clip(gray, 0.0, 1.0)

            magma_img = self.cmap(gray)              # (H,W,4) float 0..1
            rgb_render = (magma_img[:, :, :3] * 255).astype(np.uint8)  # (H,W,3) uint8
        else:
            rgb_render = self._ensure_rgb_uint8(hwc)  # (H,W,3) uint8

        # 4) Pygame wants (W,H,3)
        if not (rgb_render.ndim == 3 and rgb_render.shape[2] == 3):
            raise ValueError(f"rgb_render must be (H,W,3), got {rgb_render.shape}")

        surface = pygame.surfarray.make_surface(rgb_render.transpose(1, 0, 2))
        scaled_img = pygame.transform.scale(surface, (self.CANVAS_SIZE, self.CANVAS_SIZE))
        self.screen.blit(scaled_img, (40, 60))
        pygame.draw.rect(self.screen, self.COLOR_ACCENT, (40, 60, self.CANVAS_SIZE, self.CANVAS_SIZE), 2)

        # Labels
        y_row = self.y_val[self.current_idx]
        if isinstance(y_row, torch.Tensor):
            true_label_idx = int(torch.argmax(y_row).item())
        else:
            true_label_idx = int(np.argmax(y_row))

        meta_txt = self.font.render(
            f"Sample: {self.current_idx} | Truth: {self.class_labels[true_label_idx]} | Magma: {'ON' if self.use_magma else 'OFF'}",
            True,
            (200, 200, 200),
        )
        self.screen.blit(meta_txt, (40, 35))

        # Prediction bars
        x_off = 520
        top_pred = int(np.argmax(self.predictions))
        self.screen.blit(self.big_font.render("MODEL PREDICTION", True, self.COLOR_ACCENT), (x_off, 60))

        for i, label in enumerate(self.class_labels):
            prob = float(self.predictions[i])
            bar_y = 120 + (i * 60)

            if i == top_pred and i == true_label_idx:
                color = self.COLOR_SUCCESS
            elif i == top_pred and i != true_label_idx:
                color = self.COLOR_FAILURE
            else:
                color = (150, 150, 150)

            txt = self.font.render(f"{label}: {prob*100:4.1f}%", True, color)
            self.screen.blit(txt, (x_off, bar_y))

            pygame.draw.rect(self.screen, (20, 20, 30), (x_off, bar_y + 25, 400, 15))
            pygame.draw.rect(self.screen, color, (x_off, bar_y + 25, int(prob * 400), 15))

        footer = self.font.render("[L/R] Change | [R] Rand | [M] Magma | [Q] Quit", True, self.COLOR_ACCENT)
        self.screen.blit(footer, (40, 530))

    def run(self):
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RIGHT:
                        self.update_sample(1)
                    if event.key == pygame.K_LEFT:
                        self.update_sample(-1)
                    if event.key == pygame.K_r:
                        # Jump to a random absolute index
                        self.current_idx = int(np.random.randint(0, self.num_samples))
                        self.update_sample(0)
                    if event.key == pygame.K_m:
                        self.use_magma = not self.use_magma
                    if event.key == pygame.K_q:
                        running = False

            self.draw()
            pygame.display.flip()

        pygame.quit()
