import math


class AdaptiveEMAFilter3D:
    """
    Adaptacyjny filtr wykładniczy (EMA) dla pozycji 3D (X, Y, Z).
    - Przy małych zmianach (szum kamery) mocno wygładza (niskie alpha).
    - Przy dużych zmianach (ruch głowy) reaguje natychmiastowo (wysokie alpha).
    - Nigdy nie przestrzeliwuje wartości (brak pochodnej podatnej na niski FPS).
    """
    def __init__(self, min_alpha=0.15, max_alpha=0.75, speed_threshold=0.04):
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.speed_threshold = speed_threshold
        self.prev_coords = None

    def update(self, coords):
        if self.prev_coords is None:
            self.prev_coords = coords
            return coords

        # Obliczamy dystans 3D między poprzednią a aktualną pozycją (w metrach)
        dx = coords[0] - self.prev_coords[0]
        dy = coords[1] - self.prev_coords[1]
        dz = coords[2] - self.prev_coords[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        # Im większy ruch, tym większe alpha (mniejsze wygładzanie, brak laga)
        t = min(1.0, dist / self.speed_threshold)
        alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * t

        fx = alpha * coords[0] + (1.0 - alpha) * self.prev_coords[0]
        fy = alpha * coords[1] + (1.0 - alpha) * self.prev_coords[1]
        fz = alpha * coords[2] + (1.0 - alpha) * self.prev_coords[2]

        self.prev_coords = (fx, fy, fz)
        return self.prev_coords

    def reset(self):
        self.prev_coords = None