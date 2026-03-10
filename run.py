import subprocess
import sys
import argparse


def run_command(command: str) -> None:
    print(f"Running: {command}")
    subprocess.check_call(command, shell=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2500, help="Synthetic samples to generate")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
    parser.add_argument("--img_width", type=int, default=256, help="Training image width")
    parser.add_argument("--skip_train", action="store_true", help="Skip data generation and training")
    parser.add_argument("--skip_app", action="store_true", help="Skip launching Streamlit app")
    args = parser.parse_args()

    python_exe = sys.executable

    if not args.skip_train:
        print("--- Step 1: Generating Synthetic Data ---")
        run_command(
            f"{python_exe} scripts/create_dummy_data.py "
            f"--num_samples {args.samples} --width {args.img_width} --height 32"
        )

        print("\n--- Step 2: Training CRNN Model ---")
        run_command(
            f"{python_exe} -m src.train "
            f"--labels_path data/dummy/labels.txt "
            f"--epochs {args.epochs} "
            f"--batch_size {args.batch_size} "
            f"--img_width {args.img_width} "
            f"--save_dir ."
        )

    if not args.skip_app:
        print("\n--- Step 3: Launching Web App ---")
        run_command(f"streamlit run app.py")


if __name__ == "__main__":
    main()