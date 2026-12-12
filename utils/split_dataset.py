import os
import shutil
from sklearn.model_selection import train_test_split

def split_dataset():

    base_path = os.path.join("data", "CASIA2")
    output_path = os.path.join("data", "casia_split")

    au_path = os.path.join(base_path, "Au")
    tp_path = os.path.join(base_path, "Tp")

    # Create folders
    for split in ["train", "val", "test"]:
        for category in ["genuine", "forged"]:
            os.makedirs(os.path.join(output_path, split, category), exist_ok=True)

    def split_and_copy(files, category):
        train, temp = train_test_split(files, test_size=0.3, random_state=42)
        val, test = train_test_split(temp, test_size=0.5, random_state=42)

        for f in train:
            shutil.copy(f, os.path.join(output_path, "train", category))
        for f in val:
            shutil.copy(f, os.path.join(output_path, "val", category))
        for f in test:
            shutil.copy(f, os.path.join(output_path, "test", category))

    au_files = [os.path.join(au_path, f) for f in os.listdir(au_path)]
    tp_files = [os.path.join(tp_path, f) for f in os.listdir(tp_path)]

    print(f"Genuine images found: {len(au_files)}")
    print(f"Forged images found: {len(tp_files)}")

    split_and_copy(au_files, "genuine")
    split_and_copy(tp_files, "forged")

    print("Dataset split completed successfully!")

if __name__ == "__main__":
    split_dataset()