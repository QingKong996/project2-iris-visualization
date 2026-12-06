"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

CLASS_COLORS = ["#440154", "#21918c", "#fde725"]
CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=CLASS_COLORS,
        alpha=0.35
    )
    ax.scatter(
        X[:, 0], X[:, 1],
        c=[CLASS_COLORS[int(label)] for label in y],
        edgecolors="black",
        linewidths=0.4,
        s=30
    )

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Predicted regions and observed flowers")

    handles = [
        Patch(facecolor=color, alpha=0.35, label=name)
        for color, name in zip(CLASS_COLORS, CLASS_NAMES)
    ]
    ax.legend(handles=handles, title="Species", loc="upper left")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    for i, name in enumerate(class_names):
        ax = axes[i]

        z = probabilities[:, :, i]

        cf = ax.contourf(
            xx, yy, z,
            levels=np.linspace(0, 1, 11),
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.set_title(f"P({name})")
        ax.figure.colorbar(cf, ax=ax, label=f"P({name})")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    for label, color, name in [
        (1, "#1f77b4", "Versicolor"),
        (2, "#ff7f0e", "Virginica"),
    ]:
        mask = y == label
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            color=color,
            edgecolors="black",
            linewidths=0.3,
            s=28,
            label=name
        )

    w = model.coef_[0]
    b = model.intercept_[0]

    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 50),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
    )

    zz = -(w[0] * xx + w[1] * yy + b) / w[2]

    ax.plot_surface(xx, yy, zz, color="#d95f02", alpha=0.28)

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Decision boundary: P(virginica) = 0.5")
    ax.legend(loc="best")

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    xx, yy, zz = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 15),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 15),
        np.linspace(X[:, 2].min(), X[:, 2].max(), 15)
    )

    points = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        zz.ravel()
    ])

    probabilities = model.predict_proba(points)[:, 1]

    sc = ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=probabilities,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=10,
        depthshade=False
    )

    for label, color, name in [
        (1, "#1f77b4", "Versicolor"),
        (2, "#ff7f0e", "Virginica"),
    ]:
        mask = y == label
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            facecolors="none",
            edgecolors=color,
            linewidths=1.2,
            s=45,
            depthshade=False,
            label=name
        )

    ax.figure.colorbar(
        sc, ax=ax, label="P(virginica)"
    )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Virginica probability across feature space")
    ax.legend(loc="best")


# Task #4, slides 54–57 — boundary and probability probes together
def plot_boundary_probabilities(ax, model, X, y):
    w = model.coef_[0]
    b = model.intercept_[0]

    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 30),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
    )
    zz = -(w[0] * xx + w[1] * yy + b) / w[2]
    ax.plot_surface(xx, yy, zz, color="#777777", alpha=0.2)

    gx, gy, gz = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 12),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 12),
        np.linspace(X[:, 2].min(), X[:, 2].max(), 12)
    )
    probes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    probabilities = model.predict_proba(probes)[:, 1]

    sc = ax.scatter(
        probes[:, 0], probes[:, 1], probes[:, 2],
        c=probabilities,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=8,
        alpha=0.4,
        depthshade=False
    )

    for label, color, name in [
        (1, "#1f77b4", "Versicolor"),
        (2, "#ff7f0e", "Virginica"),
    ]:
        mask = y == label
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            color=color,
            edgecolors="black",
            linewidths=0.3,
            s=28,
            label=name
        )

    ax.figure.colorbar(sc, ax=ax, shrink=0.65, label="P(virginica)")
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Decision boundary with probability probes")
    ax.legend(loc="best")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    # raise NotImplementedError("Optional TODO: learning animation")
    W, b = state

    scores = grid @ W + b
    region = np.argmax(scores, axis=1).reshape(shape)

    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    ax.clear()

    plot_regions(ax, xx, yy, region, X, y)
