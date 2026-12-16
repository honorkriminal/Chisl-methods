import numpy as np
import matplotlib.pyplot as plt


def model(x, y, degree):
    coef = np.polyfit(x, y, degree)
    pred = np.polyval(coef, x)
    errors = y - pred
    r2 = 1 - sum(errors ** 2) / sum((y - y.mean()) ** 2)
    rmse = np.sqrt(np.mean(errors ** 2))
    print(np.round(coef, 4), round(r2, 4), round(rmse, 4))
    return coef, pred, errors


def residuals(ax, pred, errors, title):
    ax.axhline(0, color='black', linewidth=0.8)
    ax.scatter(pred, errors, s=22)
    ax.set(title=title, xlabel='Прогноз', ylabel='Остаток')


rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 30)
y = 3 * x + 2 + rng.normal(0, 1.5, 30)
y[15] += 20
x[[15, 29]] = x[[29, 15]]
y[[15, 29]] = y[[29, 15]]

print('1')
c1, p1, e1 = model(x, y, 1)
c2, p2, e2 = model(x[:-1], y[:-1], 1)
print('Остаток в точке выброса', round(e1[-1], 4))

fig, ax = plt.subplots(figsize=(8, 3), layout='constrained')
t = np.linspace(0, 10, 100)
ax.scatter(x[:-1], y[:-1], s=22)
ax.scatter(x[-1], y[-1], color='firebrick', label='Выброс')
ax.plot(t, np.polyval(c1, t), label='С выбросом')
ax.plot(t, np.polyval(c2, t), '--', label='Без выброса')
ax.set(xlabel='x', ylabel='y')
ax.legend()

fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), layout='constrained')
residuals(axes[0], p1, e1, 'С выбросом')
axes[0].scatter(p1[-1], e1[-1], color='firebrick')
residuals(axes[1], p2, e2, 'Без выброса')
plt.show()

print('2')
rng = np.random.default_rng(1)
x = rng.uniform(-5, 5, 40)
y = 0.5 * x ** 2 + x + 3 + rng.normal(0, 1, 40)
c1, p1, e1 = model(x, y, 1)
c2, p2, e2 = model(x, y, 2)
c3, p3, e3 = model(x, y, 3)

fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout='constrained')
residuals(axes[0], p1, e1, 'Линейная модель')
residuals(axes[1], p2, e2, 'Квадратичная модель')
plt.show()
