from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from tasks import plot_boundary_probabilities


def main():
    iris = load_iris()
    mask = iris.target > 0
    X = iris.data[mask][:, [1, 2, 3]]
    y = iris.target[mask]
    model = LogisticRegression(max_iter=1000).fit(X, y)

    output = Path("outputs")
    output.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    plot_boundary_probabilities(ax, model, X, y)
    fig.savefig(output / "boundary_probabilities.png", dpi=160)
    plt.close(fig)

    print("SAVED boundary_probabilities")


if __name__ == "__main__":
    main()
