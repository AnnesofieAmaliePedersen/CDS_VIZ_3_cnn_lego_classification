# imports
import argparse
import os
import matplotlib.pyplot as plt
from train_CNN import train_CNN_model
from train_CNNVGG16 import train_CNNVGG16_model

# plot history
def plot_history(H, plot_path):
    plt.figure(figsize=(12,6))

    # loss
    plt.subplot(1,2,1)
    plt.plot(H.history["loss"], label="train_loss")
    plt.plot(H.history["val_loss"], linestyle=":", label="val_loss")
    plt.title("Loss curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
   
    # accuracy
    plt.subplot(1,2,2)
    plt.plot(H.history["accuracy"], label="train_acc")
    plt.plot(H.history["val_accuracy"], linestyle=":", label="val_acc")
    plt.title("Accuracy curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

# main
def main():
    # argparse
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["CNN", "CNNVGG16"],
        help="Choose model to run")

    parser.add_argument(
        "--data",
        type=str,
        required=True,
        choices=["base", "cropped"])

    args = parser.parse_args()

    # paths
    DATA_DIR = f"in/{args.data}"
    OUTPUT_DIR = "out"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # run model
    if args.model == "CNN":
        model, H, report = train_CNN_model(DATA_DIR)

    elif args.model == "CNNVGG16":
        model, H, report = train_CNNVGG16_model(DATA_DIR)
    
    # filenames
    model_name = args.model.lower()
    data_name = args.data.lower()
    report_path = os.path.join(
    OUTPUT_DIR,
    f"{model_name}_{data_name}_classification_report.txt")

    plot_path = os.path.join(
    OUTPUT_DIR,
    f"{model_name}_{data_name}_learning_curve.png")
    
    # save plot
    plot_history(H, plot_path)

    # save report
    with open(report_path, "w") as f:
        f.write(report)

if __name__ == "__main__":
    main()