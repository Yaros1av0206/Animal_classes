from app.config import MODEL_NAMES
from app.data import get_dataloaders
from app.train import run_experiment
from app.evaluate import build_results_table, show_predictions
from app.plots import plot_accuracy_curves


def main():
    train_loader, val_loader, test_loader, num_classes, class_names = get_dataloaders()
    results = []

    for model_name in MODEL_NAMES:
        print(f"Training model: {model_name}")
        res = run_experiment(
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes
        )
        results.append(res)

    print("\n=== Results Summary ===")
    results_df = build_results_table(results)

    print("\n=== Sample Predictions ===")
    for res in results:
        show_predictions(res, test_loader, class_names, n_examples=5)

    print("\n=== Accuracy Curves ===")
    plot_accuracy_curves(results)


if __name__ == "__main__":
    main() 