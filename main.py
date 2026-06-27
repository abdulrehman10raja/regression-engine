import argparse
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

import config
from src.utils import load_dataset, save_weights, load_weights
from src.preprocessing import StandardScaler, train_test_split
from src.linear_regression import LinearRegression
from src.metrics import print_metrics
import src.visualization as viz


def cmd_train(args):
    lr     = args.lr     or config.LEARNING_RATE
    epochs = args.epochs or config.ITERATIONS

    print(f"\n[train] dataset={args.dataset}  lr={lr}  epochs={epochs}\n")

    X, y, feature_names = load_dataset(args.dataset, config)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_seed=config.RANDOM_SEED
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    print(f"  Features normalized (Z-score)  |  shape: {X_train.shape}\n")

    model = LinearRegression(learning_rate=lr, iterations=epochs,
                             log_interval=config.LOG_INTERVAL)
    model.fit(X_train, y_train)

    print_metrics(y_train, model.predict(X_train), label="Train Set")
    print_metrics(y_test,  model.predict(X_test),  label="Test Set")

    save_weights(model, config.OUTPUT_DIRS["models"])
    print(f"  Weights saved to {config.OUTPUT_DIRS['models']}/\n")

    print("[viz] Generating all plots...")
    viz.plot_cost_curve(model.cost_history, lr)
    viz.plot_learning_rate_comparison(
        X_train, y_train, config.LEARNING_RATES_TO_COMPARE, epochs
    )
    viz.plot_prediction_vs_actual(y_test, model.predict(X_test), args.dataset)
    viz.plot_residuals(y_test, model.predict(X_test))
    if args.dataset == "real":
        X_raw, y_raw, _ = load_dataset("real", config)
        viz.plot_regression_line(X_raw, y_raw, model, scaler, feature_names[0])
        viz.plot_cost_surface_3d(X_train, y_train, model)
    viz.create_animated_cost_gif(model.cost_history, lr)
    print(f"  All plots saved to {config.OUTPUT_DIRS['plots']}/\n")


def cmd_evaluate(args):
    X, y, _ = load_dataset(args.dataset, config)
    scaler   = StandardScaler()
    X_norm   = scaler.fit_transform(X)
    model    = LinearRegression()
    model    = load_weights(model, config.OUTPUT_DIRS["models"])
    print_metrics(y, model.predict(X_norm), label=f"Evaluation — {args.dataset}")


def cmd_predict(args):
    features = list(map(float, args.features.strip().split()))
    X_input  = np.array(features).reshape(1, -1)
    X_full, _, _ = load_dataset(args.dataset, config)
    scaler   = StandardScaler().fit(X_full)
    X_input  = scaler.transform(X_input)
    model    = LinearRegression()
    model    = load_weights(model, config.OUTPUT_DIRS["models"])
    print(f"\n  Input   : {features}")
    print(f"  Predict : {model.predict(X_input)[0]:.2f}\n")


def cmd_visualize(args):
    X, y, feature_names = load_dataset(args.dataset, config)
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)
    model  = LinearRegression()
    model  = load_weights(model, config.OUTPUT_DIRS["models"])
    t      = args.type

    if t in ("all", "cost"):      viz.plot_cost_curve(model.cost_history, model.learning_rate)
    if t in ("all", "compare"):   viz.plot_learning_rate_comparison(X_norm, y, config.LEARNING_RATES_TO_COMPARE)
    if t in ("all", "line") and X.shape[1] == 1:
                                  viz.plot_regression_line(X, y, model, scaler, feature_names[0])
    if t in ("all", "surface") and X_norm.shape[1] == 1:
                                  viz.plot_cost_surface_3d(X_norm, y, model)
    if t in ("all", "pred"):      viz.plot_prediction_vs_actual(y, model.predict(X_norm), args.dataset)
    if t in ("all", "residuals"): viz.plot_residuals(y, model.predict(X_norm))
    if t in ("all", "gif"):       viz.create_animated_cost_gif(model.cost_history, model.learning_rate)
    print(f"  Plots saved to {config.OUTPUT_DIRS['plots']}/")


def main():
    p = argparse.ArgumentParser(prog="week2-ml",
                                description="Week 2 — Linear Regression from Scratch")
    sub = p.add_subparsers(dest="command")

    tr = sub.add_parser("train",     help="Train the model")
    tr.add_argument("--dataset", default="real", choices=["synthetic", "real"])
    tr.add_argument("--lr",      type=float, default=None)
    tr.add_argument("--epochs",  type=int,   default=None)

    ev = sub.add_parser("evaluate",  help="Evaluate saved model")
    ev.add_argument("--dataset", default="real", choices=["synthetic", "real"])

    pr = sub.add_parser("predict",   help="Predict for new input")
    pr.add_argument("--features", required=True)
    pr.add_argument("--dataset",  default="real", choices=["synthetic", "real"])

    vs = sub.add_parser("visualize", help="Regenerate plots")
    vs.add_argument("--dataset", default="real", choices=["synthetic", "real"])
    vs.add_argument("--type",    default="all",
                    choices=["all","cost","compare","line","surface","pred","residuals","gif"])

    args = p.parse_args()
    {"train": cmd_train, "evaluate": cmd_evaluate,
     "predict": cmd_predict, "visualize": cmd_visualize}.get(
        args.command, lambda _: p.print_help())(args)


if __name__ == "__main__":
    main()
