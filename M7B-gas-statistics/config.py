from scipy.constants import Boltzmann as K
from scipy.constants import atomic_mass

# Аргон, как в М7А
MASS: float = 39.948 * atomic_mass
D: float = 3.4e-10  # диаметр, м
TEMP: float = 300.0  # начальная температура по кинетической энергии, К

GRID: tuple[int, int, int] = (10, 10, 10)
WIDTH: float = 36 * D  # сторона квадратного дна, м
HEIGHT: float = 72 * D  # высота сосуда, м
LAYER: float = 16 * D  # высота начального слоя, м
SEED: int = 42

for name, value in {
    "MASS": MASS,
    "D": D,
    "TEMP": TEMP,
    "HEIGHT": HEIGHT,
    "WIDTH": WIDTH,
}.items():
    if value <= 0:
        raise ValueError(f"{name} должен быть больше нуля. {name}={value}")

# Усиленное поле, чтобы перепад потенциальной энергии был порядка kT
G: float = K * TEMP / (MASS * HEIGHT)  # м/с²

DT: float = 0.04 * D / (K * TEMP / MASS) ** 0.5  # с
MAX_TRAVEL: float = 0.4 * D  # предел сближения за шаг, м
BLOCK: int = 100  # шагов между измерениями
BLOCKS: int = 160
TAIL: int = 80  # последние блоки для статистики
BINS: int = 30  # столбцов гистограммы
