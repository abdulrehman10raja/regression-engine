import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import os

PLOT_DIR = "outputs/plots"
STYLE = {
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d27",
    "axes.edgecolor": "#3d4060",
    "axes.labelcolor": "#c8cde4",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.titlecolor": "#e0e4ff",
    "xtick.color": "#8890b0",
    "ytick.color": "#8890b0",
    "grid.color": "#2a2d3e",
    "grid.linewidth": 0.6,
    "text.color": "#c8cde4",
    "legend.facecolor": "#1a1d27",
    "legend.edgecolor": "#3d4060",
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "savefig.facecolor": "#0f1117",
    "savefig.dpi": 150,
    "font.family": "monospace",
}

COLORS = {
    "primary": "#6c8fff",
    "secondary": "#ff7e7e",
    "accent": "#7effc4",
    "warn": "#ffb347",
    "scatter": "#a78bfa",
    "line": "#6c8fff",
    "residual": "#ff7e7e",
    "surface": "viridis",
}


def _save(fig, name):
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {path}")
    return path


def plot_learning_rate_comparison(X, y, learning_rates, iterations=1000, log_interval=100):
    from src.linear_regression import LinearRegression

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Gradient Descent — Learning Rate Comparison", fontsize=15, color="#e0e4ff", y=1.02)

        lr_colors = [COLORS["accent"], COLORS["primary"], COLORS["secondary"]]
        labels = ["α too small", "α just right", "α too large"]

        for idx, (lr, ax) in enumerate(zip(learning_rates, axes)):
            model = LinearRegression(learning_rate=lr, iterations=iterations, log_interval=iterations+1)
            model.fit(X, y)

            costs = model.cost_history
            ax.plot(costs, color=lr_colors[idx], linewidth=2)
            ax.set_title(f"α = {lr}  |  {labels[idx]}", color="#e0e4ff", fontsize=11)
            ax.set_xlabel("Iterations")
            ax.set_ylabel("Cost J(θ)")
            ax.grid(True, alpha=0.3)
            ax.tick_params(colors="#8890b0")

            final = costs[-1]
            if not np.isnan(final) and not np.isinf(final):
                ax.annotate(
                    f"Final: {final:.4f}",
                    xy=(len(costs) - 1, final),
                    xytext=(0.55, 0.6),
                    textcoords="axes fraction",
                    color=lr_colors[idx],
                    fontsize=9,
                    arrowprops=dict(arrowstyle="->", color=lr_colors[idx], lw=1),
                )

        plt.tight_layout()
        return _save(fig, "learning_rate_comparison.png")


def plot_cost_curve(cost_history, learning_rate):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(cost_history, color=COLORS["primary"], linewidth=2)
        ax.fill_between(range(len(cost_history)), cost_history, alpha=0.15, color=COLORS["primary"])
        ax.set_title(f"Cost Function J(θ) over Iterations  (α={learning_rate})", color="#e0e4ff")
        ax.set_xlabel("Iterations")
        ax.set_ylabel("Cost J(θ)")
        ax.grid(True, alpha=0.3)
        return _save(fig, "cost_curve.png")


def plot_regression_line(X_raw, y, model, scaler=None, feature_name="Feature"):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 6))

        if X_raw.shape[1] == 1:
            x_vals = X_raw[:, 0]
            x_line = np.linspace(x_vals.min(), x_vals.max(), 200).reshape(-1, 1)

            if scaler is not None:
                x_line_norm = scaler.transform(x_line)
            else:
                x_line_norm = x_line

            y_line = model.predict(x_line_norm)

            ax.scatter(x_vals, y, color=COLORS["scatter"], alpha=0.7, s=50, label="Data points", zorder=3)
            ax.plot(x_line, y_line, color=COLORS["line"], linewidth=2.5, label=f"Fitted line (α={model.learning_rate})")
            ax.set_xlabel(feature_name)
            ax.set_ylabel("Target")
            ax.set_title(f"Linear Regression Fit — {feature_name} vs Target", color="#e0e4ff")
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, "Regression line: multivariate\n(use prediction vs actual plot)",
                    ha="center", va="center", color=COLORS["accent"], fontsize=12, transform=ax.transAxes)

        return _save(fig, "regression_line.png")


def plot_prediction_vs_actual(y_true, y_pred, dataset_name=""):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 8))

        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], color=COLORS["accent"], linewidth=1.5, linestyle="--", label="Perfect fit", zorder=2)
        ax.scatter(y_true, y_pred, color=COLORS["scatter"], alpha=0.65, s=50, zorder=3, label="Predictions")
        ax.set_xlabel("Actual values")
        ax.set_ylabel("Predicted values")
        ax.set_title(f"Prediction vs Actual — {dataset_name}", color="#e0e4ff")
        ax.legend()
        ax.grid(True, alpha=0.3)

        return _save(fig, "prediction_vs_actual.png")


def plot_residuals(y_true, y_pred):
    with plt.rc_context(STYLE):
        residuals = y_true - y_pred
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Residual Analysis", fontsize=14, color="#e0e4ff")

        axes[0].scatter(y_pred, residuals, color=COLORS["residual"], alpha=0.65, s=50)
        axes[0].axhline(0, color=COLORS["accent"], linewidth=1.5, linestyle="--")
        axes[0].set_xlabel("Predicted values")
        axes[0].set_ylabel("Residuals")
        axes[0].set_title("Residuals vs Predicted", color="#e0e4ff")
        axes[0].grid(True, alpha=0.3)

        axes[1].hist(residuals, bins=20, color=COLORS["primary"], alpha=0.75, edgecolor="#3d4060")
        axes[1].set_xlabel("Residual value")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Residual Distribution", color="#e0e4ff")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        return _save(fig, "residuals.png")


def plot_cost_surface_3d(X, y, model):
    if X.shape[1] != 1:
        print("  [info] 3D surface only available for univariate regression — skipping.")
        return

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(13, 6))
        fig.patch.set_facecolor("#0f1117")

        w_vals = np.linspace(model.weights[0] - 60, model.weights[0] + 60, 80)
        b_vals = np.linspace(model.bias - 30, model.bias + 30, 80)
        W, B = np.meshgrid(w_vals, b_vals)

        m = len(y)
        J = np.zeros_like(W)
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                y_pred = X[:, 0] * W[i, j] + B[i, j]
                J[i, j] = (1 / (2 * m)) * np.sum((y_pred - y) ** 2)

        ax3d = fig.add_subplot(121, projection="3d")
        ax3d.set_facecolor("#1a1d27")
        surf = ax3d.plot_surface(W, B, J, cmap=COLORS["surface"], alpha=0.75, linewidth=0)
        ax3d.set_xlabel("θ₁ (weight)", color="#8890b0", labelpad=6)
        ax3d.set_ylabel("θ₀ (bias)", color="#8890b0", labelpad=6)
        ax3d.set_zlabel("J(θ)", color="#8890b0", labelpad=6)
        ax3d.set_title("Cost Surface", color="#e0e4ff", pad=10)
        ax3d.tick_params(colors="#8890b0", labelsize=7)

        step = max(1, len(model.cost_history) // 60)
        history_w = []
        history_b = []
        history_j = []
        w_track = 0.0
        b_track = 0.0
        from src.gradient_descent import GradientDescent
        opt = GradientDescent(model.learning_rate)
        for i in range(len(model.cost_history)):
            y_pred = X[:, 0] * w_track + b_track
            cost = (1 / (2 * m)) * np.sum((y_pred - y) ** 2)
            dw = (1 / m) * (X.T @ (y_pred - y))
            db = (1 / m) * np.sum(y_pred - y)
            if i % step == 0:
                history_w.append(w_track)
                history_b.append(b_track)
                history_j.append(cost)
            w_arr, b_track = opt.step(np.array([w_track]), b_track, dw, db)
            w_track = float(w_arr[0])

        ax3d.plot(history_w, history_b, history_j,
                  color=COLORS["secondary"], linewidth=2, zorder=5, label="Descent path")
        ax3d.scatter([history_w[0]], [history_b[0]], [history_j[0]],
                     color=COLORS["warn"], s=60, zorder=6, label="Start")
        ax3d.scatter([history_w[-1]], [history_b[-1]], [history_j[-1]],
                     color=COLORS["accent"], s=60, zorder=6, label="End")
        ax3d.legend(loc="upper right", fontsize=8)

        ax2d = fig.add_subplot(122)
        ax2d.set_facecolor("#1a1d27")
        contour = ax2d.contourf(W, B, J, levels=40, cmap=COLORS["surface"], alpha=0.85)
        ax2d.contour(W, B, J, levels=20, colors="white", alpha=0.12, linewidths=0.5)
        fig.colorbar(contour, ax=ax2d, label="Cost J(θ)", shrink=0.85)
        ax2d.plot(history_w, history_b, color=COLORS["secondary"], linewidth=2, zorder=5)
        ax2d.scatter(history_w[0], history_b[0], color=COLORS["warn"], s=60, zorder=6, label="Start")
        ax2d.scatter(history_w[-1], history_b[-1], color=COLORS["accent"], s=60, zorder=6, label="End")
        ax2d.set_xlabel("θ₁ (weight)", color="#8890b0")
        ax2d.set_ylabel("θ₀ (bias)", color="#8890b0")
        ax2d.set_title("Contour Map — Descent Path", color="#e0e4ff")
        ax2d.tick_params(colors="#8890b0")
        ax2d.legend(fontsize=9)

        plt.tight_layout()
        return _save(fig, "cost_surface_3d.png")


def create_animated_cost_gif(cost_history, learning_rate):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_facecolor("#1a1d27")
        ax.set_xlim(0, len(cost_history))
        ax.set_ylim(0, max(cost_history) * 1.1)
        ax.set_xlabel("Iterations")
        ax.set_ylabel("Cost J(θ)")
        ax.set_title(f"Gradient Descent Convergence  (α={learning_rate})", color="#e0e4ff")
        ax.grid(True, alpha=0.3)

        line, = ax.plot([], [], color=COLORS["primary"], linewidth=2)
        fill = ax.fill_between([], [], alpha=0)
        point, = ax.plot([], [], "o", color=COLORS["warn"], markersize=7)
        cost_text = ax.text(0.65, 0.85, "", transform=ax.transAxes,
                            color=COLORS["accent"], fontsize=10)

        frames = np.unique(np.concatenate([
            np.linspace(0, len(cost_history) - 1, 80).astype(int),
            [len(cost_history) - 1],
        ]))

        def animate(frame_idx):
            i = frames[frame_idx]
            x_data = list(range(i + 1))
            y_data = cost_history[:i + 1]
            line.set_data(x_data, y_data)
            point.set_data([i], [cost_history[i]])
            cost_text.set_text(f"Iter: {i+1}\nCost: {cost_history[i]:.4f}")

            nonlocal fill
            for coll in ax.collections:
                coll.remove()
            ax.fill_between(x_data, y_data, alpha=0.15, color=COLORS["primary"])
            return line, point, cost_text

        ani = animation.FuncAnimation(
            fig, animate, frames=len(frames), interval=60, blit=False
        )

        os.makedirs(PLOT_DIR, exist_ok=True)
        gif_path = os.path.join(PLOT_DIR, "cost_animation.gif")
        ani.save(gif_path, writer="pillow", fps=20)
        plt.close(fig)
        print(f"  [saved] {gif_path}")
        return gif_path
