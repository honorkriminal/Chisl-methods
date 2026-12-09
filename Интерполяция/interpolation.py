import numpy as np
import matplotlib.pyplot as plt


def linear_interp(nodes, values, x):
    if x < nodes[0] or x > nodes[-1]:
        raise ValueError("Точка вне диапазона узлов")
    i = max(0, np.searchsorted(nodes, x) - 1)
    t = (x - nodes[i]) / (nodes[i + 1] - nodes[i])
    return values[i] + t * (values[i + 1] - values[i])


def lagrange(nodes, values, x):
    result = 0.0
    for i, xi in enumerate(nodes):
        basis = 1.0
        for j, xj in enumerate(nodes):
            if i != j:
                basis = basis * (x - xj) / (xi - xj)
        result += values[i] * basis
    return result


def exp_task():
    nodes = np.arange(5)
    values = np.array([1.0, 2.718, 7.389, 20.086, 54.598])
    rows = []
    for x in [0.5, 1.5, 2.5, 3.5]:
        exact = np.exp(x)
        linear = linear_interp(nodes, values, x)
        poly = lagrange(nodes, values, x)
        rows.append((x, exact, linear, abs(linear-exact), poly, abs(poly-exact)))

    grid = np.linspace(0, 4, 500)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(grid, np.exp(grid), color="black", label="Точная функция")
    ax.plot(grid, [linear_interp(nodes, values, x) for x in grid],
            color="steelblue", label="Линейная")
    ax.plot(grid, lagrange(nodes, values, grid), "--", color="darkorange", label="Лагранж")
    ax.scatter(nodes, values, color="black", s=18, label="Узлы", zorder=3)
    ax.set(xlabel="x", ylabel="y")
    ax.grid(alpha=0.2)
    ax.legend()
    return rows, fig


def runge(x):
    return 1 / (1 + 25 * x**2)


def runge_task():
    grid = np.linspace(-1, 1, 500)
    fig, axes = plt.subplots(2, 2, figsize=(8, 5), layout="constrained")
    rows = []
    for n, ax in zip([4, 8, 12, 16], axes.flat):
        nodes = np.linspace(-1, 1, n + 1)
        values = runge(nodes)
        poly = lagrange(nodes, values, grid)
        rows.append((n, len(nodes), np.max(np.abs(poly - runge(grid)))))
        ax.plot(grid, runge(grid), color="black", label="Точная функция")
        ax.plot(grid, poly, "--", color="steelblue", label="Лагранж")
        ax.scatter(nodes, values, color="darkorange", s=14, zorder=3, label="Узлы")
        ax.set(title=f"n = {n}", xlabel="x", ylabel="y")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    return rows, fig


if __name__ == "__main__":
    rows, fig = exp_task()
    print("x | exp(x) | Линейная | Ошибка | Лагранж | Ошибка")
    for row in rows:
        print(" | ".join(f"{value:.6f}" for value in row))
    rows, fig = runge_task()
    print("n | Узлов | Максимальная ошибка")
    for n, count, error in rows:
        print(f"{n} | {count} | {error:.6f}")
    plt.show()
