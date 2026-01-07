import argparse
import tensorflow as tf
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import seaborn as sns
import matplotlib.pyplot as plt
import math

from src.data import make_datasets

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / 'results'
METRICS_FILE = RESULTS_DIR / 'metrics.csv'
MISCLASSIFIED_DIR = RESULTS_DIR / 'misclassified'

def plot_confusion_matrix(y_true, y_pred, class_names, model_name):
    """
    Plots and saves a confusion matrix.

    A confusion matrix is a powerful visualization for understanding a classifier's performance.
    It shows which classes are commonly confused with one another. The diagonal elements
    represent the number of points for which the predicted label is equal to the true label,
    while off-diagonal elements are those that are mislabeled.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    
    plots_dir = RESULTS_DIR / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = plots_dir / f'confusion_{model_name}.png'
    plt.savefig(save_path, dpi=300)
    print(f"Confusion Matrix saved to: {save_path}")
    plt.close()

def analyze_misclassified_images(test_ds, y_true, y_pred, class_names, model_name, num_images=25):
    """
    Finds, saves, and displays images that the model predicted incorrectly.
    
    This qualitative analysis is crucial for understanding *why* a model fails. It can
    reveal ambiguous images, systematic errors, or weaknesses in the model's feature extraction.
    """
    print("\n--- Starting analysis of misclassified cases ---")
    
    # Find the indices where the predicted label does not match the true label.
    misclassified_indices = np.where(y_pred != y_true)[0]
    
    if len(misclassified_indices) == 0:
        print("Excellent! No misclassified images found in the test set.")
        return

    print(f"Found {len(misclassified_indices)} misclassified images.")

    save_dir = MISCLASSIFIED_DIR / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # The `test_ds` is a batched tf.data.Dataset. To access individual images by index,
    # we first need to unbatch it and concatenate all images into a single NumPy array.
    all_images = np.concatenate([x for x, y in test_ds], axis=0)

    # We'll visualize a sample of the misclassified images
    sample_indices = misclassified_indices[:min(len(misclassified_indices), num_images)]
    
    num_samples = len(sample_indices)
    cols = 5
    rows = math.ceil(num_samples / cols)
    
    plt.figure(figsize=(15, 3 * rows))
    for i, idx in enumerate(sample_indices):
        plt.subplot(rows, cols, i + 1)
        
        image = all_images[idx]
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        
        # `matplotlib.imshow` expects float values in the range [0, 1] or integer values in [0, 255].
        image_to_show = image / 255.0
        
        plt.imshow(image_to_show)
        plt.title(f"True: {true_label}\nPred: {pred_label}", fontsize=10)
        plt.axis('off')

        # When saving the image file, it's better to use the original [0, 255] range
        im_to_save = tf.keras.preprocessing.image.array_to_img(image)
        im_to_save.save(save_dir / f"idx_{idx}_true_{true_label}_pred_{pred_label}.png")
        
    plt.tight_layout()
    plot_save_path = RESULTS_DIR / 'plots' / f'misclassified_{model_name}.png'
    plt.savefig(plot_save_path, dpi=300)
    print(f"Plot of misclassified images saved to: {plot_save_path}")
    print(f"Individual misclassified image files saved to: {save_dir}")
    plt.close()


def evaluate(model_path: str, image_size=(96, 96), batch_size=64):
    """
    Main function to load a trained model and evaluate its performance on the test set.
    """
    print(f"--- Starting evaluation for model: {model_path} ---")
    
    # 1. Load the model
    print("\n[Step 1/5] Loading model...")
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    # Extract the model's base name from its file path for naming output files.
    model_name = Path(model_path).stem.replace('_best', '').replace('_final', '')

    # 2. Prepare the test data
    print("\n[Step 2/5] Preparing test data...")
    _, _, test_ds, class_names = make_datasets(
        image_size=tuple(image_size),
        batch_size=batch_size
    )

    # 3. Perform predictions
    print("\n[Step 3/5] Performing predictions on the test set...")
    # Extract the ground truth labels from the test dataset.
    y_true = np.concatenate([y for x, y in test_ds], axis=0)
    
    predictions = model.predict(test_ds)
    y_pred = np.argmax(predictions, axis=1)

    # 4. Calculate metrics
    print("\n[Step 4/5] Calculating evaluation metrics...")
    # `average='macro'` calculates metrics for each label, and finds their unweighted mean.
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')

    print(f"Evaluation results for model '{model_name}':")
    print(f"  - Accuracy:          {accuracy:.4f}")
    print(f"  - Precision (Macro): {precision:.4f}")
    print(f"  - Recall (Macro):    {recall:.4f}")
    print(f"  - F1-score (Macro):  {f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # 5. Save the results
    print("\n[Step 5/5] Saving results...")
    # 5.1. Save the Confusion Matrix plot
    plot_confusion_matrix(y_true, y_pred, class_names, model_name)
    
    # 5.2. Append metrics to a central CSV file for easy comparison across experiments.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    metrics_data = {
        'model': [model_name],
        'accuracy': [round(accuracy, 4)],
        'precision_macro': [round(precision, 4)],
        'recall_macro': [round(recall, 4)],
        'f1_macro': [round(f1, 4)]
    }
    df = pd.DataFrame(metrics_data)

    if not METRICS_FILE.exists():
        df.to_csv(METRICS_FILE, index=False)
    else:
        df.to_csv(METRICS_FILE, mode='a', header=False, index=False)
    
    print(f"Metrics appended to: {METRICS_FILE}")
    
    # 5.3. Analyze and save misclassified images
    analyze_misclassified_images(test_ds, y_true, y_pred, class_names, model_name)
    
    print(f"\n--- Evaluation complete for model: {model_name} ---")