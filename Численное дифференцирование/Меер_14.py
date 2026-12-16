import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter


def forward_diff(y, h):
    res = np.full_like(y, np.nan)
    res[:-1] = (y[1:] - y[:-1]) / h
    return res

def backward_diff(y, h):
    res = np.full_like(y, np.nan)
    res[1:] = (y[1:] - y[:-1]) / h
    return res

def central_diff(y, h):
    res = np.full_like(y, np.nan)
    res[1:-1] = (y[2:] - y[:-2]) / (2 * h)
    return res

def second_central(y, h):
    res = np.full_like(y, np.nan)
    res[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2
    return res


def derivatives(y, h):
    return [forward_diff(y, h), central_diff(y, h), backward_diff(y, h)]


def acceleration(y, h):
    center = second_central(y, h)
    right = np.full_like(y, np.nan)
    left = np.full_like(y, np.nan)
    right[:-2] = center[1:-1]
    left[2:] = center[1:-1]
    return [right, center, left]


def error(y, exact):
    return np.nanmean(np.abs(y[1:-1] - exact[1:-1]))


def draw(ax, t, values, title):
    for y, name, style in zip(values, names, [">--", "o-", "<:"]):
        ax.plot(t, y, style, label=name, markersize=4, fillstyle="none")
    ax.set_ylabel(title)
    ax.grid(True, alpha=0.4)


def show_table(t, y, values, title):
    print(title)
    for i in range(len(t)):
        print(f"{t[i]:6.2f} {y[i]:9.4f}", end="")
        for row in values:
            print("         —" if np.isnan(row[i]) else f"{row[i]:10.4f}", end="")
        print()


print("1")
steps = [0.2, 0.1, 0.05, 0.025]
names = ["Правая", "Центральная", "Левая"]
orders = ["O(h)", "O(h²)", "O(h)"]
errors = []

for h in steps:
    t = np.arange(0, np.pi, h)
    y = np.sin(t)
    exact = np.cos(t)
    values = derivatives(y, h)
    errors.append([error(row, exact) for row in values])
    if h == 0.1:
        show_table(t, y, values, "     t    sin(t)    Правая    Центр     Левая")
        x = np.linspace(0, np.pi, 300)
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        axes[0].plot(x, np.sin(x), color="purple")
        axes[0].set_ylabel("sin(t)")
        axes[0].grid(True)
        axes[1].plot(x, np.cos(x), "k--", label="cos(t)")
        draw(axes[1], t, values, "Производная")
        axes[1].legend(ncol=4, fontsize=9)
        axes[1].set_xlabel("t")
        axes[1].set_xlim(0, np.pi)
        axes[1].set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi],
                           ["0", "π/4", "π/2", "3π/4", "π"])
        plt.tight_layout()

errors = np.array(errors)
print("\nСредняя абсолютная ошибка")
print("Схема          Порядок    h=0.2     h=0.1    h=0.05   h=0.025   Снижение 0.1 → 0.05   Наклон")
plt.figure(figsize=(7, 4))
for i in range(3):
    e = errors[:, i]
    slope = np.polyfit(np.log(steps), np.log(e), 1)[0]
    print(f"{names[i]:14} {orders[i]:7} {e[0]:9.6f} {e[1]:9.6f} {e[2]:9.6f} {e[3]:9.6f}"
          f" {e[1] / e[2]:15.2f} {slope:13.2f}")
    plt.loglog(steps, e, [">--", "o-", "<:"][i], label=names[i], fillstyle="none")

plt.xlabel("Шаг h")
plt.ylabel("Средняя абсолютная ошибка")
plt.xticks(steps, steps)
plt.minorticks_off()
plt.grid(True)
plt.legend()
plt.tight_layout()

print(f"При h = 0.1 ошибка центральной схемы примерно в {errors[1, 0] / errors[1, 1]:.0f} раза меньше, чем у односторонних .")
print("При уменьшении шага вдвое ошибка правой и левой схем упала примерно в 2 раза, а центральной в 4 раза .")
print("Наклоны близки к 1, 2 и 1, что совпадает с теорией .")
print("При вычитании значений справа и слева члены с h² сокращаются, а после деления на 2h остаётся ошибка порядка h² .")

print("\n2")
h = 0.25
t = np.arange(0, 4 + h, h)
s = 3 * t**2 - 2 * t + 5
v_true = 6 * t - 2
a_true = np.full_like(t, 6.0)
rng = np.random.default_rng(42)
s_noisy = s + rng.normal(0, 0.05, len(t))
s_smooth = savgol_filter(s_noisy, 7, 3)

fig = plt.figure(figsize=(11, 8), layout="constrained")
grid = fig.add_gridspec(3, 3)
ax = fig.add_subplot(grid[0, :])
ax.plot(t, s, label="Без шума")
ax.plot(t, s_noisy, "rx", label="С шумом")
ax.plot(t, s_smooth, "g--", label="После сглаживания")
ax.set_ylabel("Положение, м")
ax.legend()
ax.grid(True)

labels = ["Без шума", "С шумом", "После сглаживания"]
table = []
for i, y in enumerate([s, s_noisy, s_smooth]):
    v = derivatives(y, h)
    a = acceleration(y, h)
    print(labels[i])
    show_table(t, y, v + a, "     t         s   v прав.   v центр   v лев.    a прав.   a центр   a лев.")
    table.append([error(row, v_true) for row in v] + [error(row, a_true) for row in a])
    ax1 = fig.add_subplot(grid[1, i])
    ax2 = fig.add_subplot(grid[2, i])
    ax1.set_title(labels[i])
    ax1.plot(t, v_true, "k--", label="Точно")
    ax2.plot(t, a_true, "k--")
    draw(ax1, t, v, "v, м/с")
    draw(ax2, t, a, "a, м/с²")
    ax2.set_xlabel("Время, с")
    if i == 0:
        ax1.legend(fontsize=8, loc="upper left", ncol=2)

print("Средняя абсолютная ошибка")
print("Величина                     Без шума    С шумом    После сглаживания")
rows = [f"{value} ({name.lower()})" for value in ["Скорость", "Ускорение"] for name in names]
for i in range(6):
    print(f"{rows[i]:28} {table[0][i]:8.4f} {table[1][i]:10.4f} {table[2][i]:16.4f}")

print("Без шума центральная схема точно дала скорость и ускорение .")
print("Шум сильнее повлиял на ускорение, потому что во второй разности делим на h², а в центральной разности для скорости на 2h .")
print(f"После сглаживания ошибка ускорения уменьшилась с {table[1][4]:.4f} до {table[2][4]:.4f} м/с² .")
print("Для этой параболы ускорение постоянно, поэтому для одной оценки в середине отрезка лучше взять самый большой шаг 2 с .")
print("Тогда шум влияет меньше, но получить такой же расчёт для всех 15 внутренних точек уже нельзя .")

print("\n3")
t = np.arange(0, 24, 2)
T = np.array([15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 23.1, 24.0, 23.2, 20.1, 17.5, 15.8])
h = 2
v = derivatives(T, h)
acc = acceleration(T, h)
right, center, left = v
a = acc[1]
show_table(t, T, v + acc, "   Час        °C   v прав.   v центр   v лев.    a прав.   a центр   a лев.")

rise = np.nanargmax(right)
fall = np.nanargmin(right)
peak = np.argmax(T)
print(f"Быстрее всего теплело с {t[rise]} до {t[rise+1]} ч ({right[rise]:.2f} °C/ч) .")
print(f"Быстрее всего холодало с {t[fall]} до {t[fall+1]} ч ({right[fall]:.2f} °C/ч) .")
print(f"По центральной схеме самый быстрый рост в {t[np.nanargmax(center)]} ч, спад в {t[np.nanargmin(center)]} ч .")
print(f"Максимальная температура {T[peak]} °C в {t[peak]} ч .")
for i in range(1, len(t) - 2):
    if a[i] * a[i+1] < 0:
        print(f"Ускорение меняет знак между {t[i]} и {t[i+1]} ч .")
print("В максимуме температуры знак меняет скорость, а ускорение в 14 ч отрицательное .")

sigma = 0.2
print(f"Погрешность скорости около {sigma/h} °C/ч, ускорения около {sigma/h**2} °C/ч² .")
print(f"Ускорение меняется от {np.nanmin(a):.3f} до {np.nanmax(a):.3f} °C/ч², поэтому одной погрешностью весь разброс объяснить нельзя .")

fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
draw(axes[0], t, v, "Скорость, °C/ч")
draw(axes[1], t, acc, "Ускорение, °C/ч²")
for ax in axes:
    ax.legend(ncol=3, fontsize=9)
axes[1].set_xlabel("Час")
axes[1].set_xticks(t)
for ax in axes:
    ax.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()

print("На графике ускорения заметны даже небольшие ошибки измерений, так как значение в центральной точке берётся дважды .")
print("Чтобы уменьшить скачки, можно сгладить температуру перед расчётом .")
print("По 12 измерениям за сутки я бы оценивал скорость изменения температуры, а ускорение использовал только как дополнительный показатель .")
plt.show()
