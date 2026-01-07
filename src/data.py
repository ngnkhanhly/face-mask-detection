import tensorflow as tf
from pathlib import Path
import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers
from pathlib import Path
import kagglehub

DATA_DIR = Path(
    kagglehub.dataset_download("shiekhburhan/face-mask-dataset")
)


# Define a sequential model for data augmentation.
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal", seed=42),
    # The factor 0.03 means rotation in the range [-10.8, 10.8] degrees (0.03 * 360).
    layers.RandomRotation(0.03, seed=42),
    layers.RandomZoom(0.03, seed=42),
    layers.RandomContrast(0.1, seed=42),
    layers.RandomTranslation(height_factor=0.05, width_factor=0.05, seed=42),
    layers.RandomBrightness(factor=0.05, seed=42)
], name="data_augmentation")

def make_datasets(image_size=(96, 96), batch_size=64, test_split=0.2, val_split=0.1, use_augmentation=False, seed=42):
    """
    Creates and returns train, validation, and test datasets from a root directory.
    The final split ratio with default values is: train (70%), val (10%), test (20%).

    Args:
        image_size (tuple): The target size for the images (height, width).
        batch_size (int): The number of samples per batch.
        test_split (float): The proportion of the dataset to reserve for the test set.
        val_split (float): The proportion of the remaining data (after test split) to reserve for the validation set.
        use_augmentation (bool): If True, applies data augmentation to the training set.
        seed (int): A random seed for shuffling and data splitting to ensure reproducibility.

    Returns:
        tuple: (train_ds, val_ds, test_ds, class_names).
    """
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found at '{DATA_DIR}'.")

    # 1. Collect all file paths and their corresponding labels
    print("--- Step 1: Collecting file paths and labels ---")
    image_extensions = ["*.png", "*.jpg", "*.jpeg"]
    filepaths = []
    # The `glob('**/*.ext')` pattern recursively finds all files with a given extension in the directory.
    for ext in image_extensions:
        filepaths.extend(list(DATA_DIR.glob(f'**/{ext}')))

    # Extract labels from the directory structure
    labels = [fp.parent.parent.name for fp in filepaths]

    # Convert class names (strings) to integer
    class_names = sorted(list(set(labels)))
    label_to_id = {name: i for i, name in enumerate(class_names)}
    image_labels = [label_to_id[lbl] for lbl in labels]

    print(f"Found {len(filepaths)} images belonging to {len(class_names)} classes.")
    print(f"Classes: {class_names}")

    # Convert Path objects to strings, as scikit-learn functions expect string paths.
    filepaths_str = [str(fp) for fp in filepaths]

    # 2. Split data into training and test sets (with stratification)
    print("\n--- Step 2: Splitting the data ---")
    # The `stratify` parameter ensures that the proportion of classes
    train_val_files, test_files, train_val_labels, test_labels = train_test_split(
        filepaths_str, image_labels, test_size=test_split, random_state=seed, stratify=image_labels
    )
    
    # 3. Split the remaining data into training and validation sets (also with stratification)
    train_files, val_files, train_labels, val_labels = train_test_split(
        train_val_files, train_val_labels, test_size=val_split, random_state=seed, stratify=train_val_labels
    )
    print(f"Data split completed: {len(train_files)} training, {len(val_files)} validation, {len(test_files)} test samples.")

    # 4. Create tf.data.Dataset objects from the split file lists
    print("\n--- Step 3: Creating tf.data.Datasets ---")
    
    def create_dataset(files, labels):
        """Helper function to create a dataset from file paths and labels."""
        # `from_tensor_slices` creates a dataset where each element is a pair (filepath, label).
        ds = tf.data.Dataset.from_tensor_slices((files, labels))
        
        def parse_image(filename, label):
            """Reads and preprocesses a single image."""
            image = tf.io.read_file(filename)
            image = tf.io.decode_png(image, channels=3)
            image = tf.image.resize(image, image_size)
            return image, label
            
        # `map` applies the `parse_image` function to every element in the dataset.
        # `num_parallel_calls=tf.data.AUTOTUNE` allows TensorFlow to parallelize the mapping operation
        return ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = create_dataset(train_files, train_labels)
    val_ds = create_dataset(val_files, val_labels)
    test_ds = create_dataset(test_files, test_labels)

    # 5. Normalize, shuffle, and optimize the data pipeline
    print("\n--- Step 4: Optimizing the data pipeline ---")

    def configure_dataset(ds, shuffle=False, augment=False):
        """
        Applies final configurations to the dataset for performance.
        The order of these operations is important for efficiency.
        """
        # Caches the dataset in memory or on local storage after the first epoch. Placed here (after mapping) because the parsing/resizing is the most expensive part.
        ds = ds.cache()
    
        if shuffle:
            ds = ds.shuffle(buffer_size=1000, seed=seed)
            
        # Groups the data into batches
        ds = ds.batch(batch_size)
        
        if augment:
            ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y), 
                        num_parallel_calls=tf.data.AUTOTUNE)
        
        # Prefetches data to the GPU. While the GPU is training on the current batch, the CPU is preparing the next batch in parallel.
        ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
        
        return ds
    
    print(f"Applying Data Augmentation to the training set: {use_augmentation}")
    train_ds = configure_dataset(train_ds, shuffle=True, augment=use_augmentation) 
    val_ds = configure_dataset(val_ds)
    test_ds = configure_dataset(test_ds)
    
    print("Successfully created and optimized all datasets.")
    
    return train_ds, val_ds, test_ds, class_names