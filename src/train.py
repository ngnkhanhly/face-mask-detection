import argparse
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
import yaml
import os

from src.data import make_datasets
from src.models import build_custom_cnn, build_transfer_model, get_compiled_model

# '2' means only errors will be printed.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
tf.get_logger().setLevel('ERROR')

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / 'artifacts'
RESULTS_DIR = ROOT_DIR / 'results'

def plot_training_curves(history, model_name):
    """
    Plots and saves accuracy and loss curves from a Keras training history object.
    """
    # Create the directory for plots if it doesn't already exist.
    plots_dir = RESULTS_DIR / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract data from the history object.
    # The history object is a dictionary containing the metrics recorded at the end of each epoch.
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    # Create the plots
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    # Save the plot to a file
    save_path = plots_dir / f'acc_loss_{model_name}.png'
    plt.savefig(save_path, dpi=300)
    print(f"Training curves plot saved to: {save_path}")
    plt.close()


def train(config):
    """
    Main function to orchestrate the entire training process.
    It takes a configuration dictionary, making the training pipeline flexible and reproducible.
    """
    print("--- Starting the training process ---")
    print("Using the following configuration:")
    print(config)
    
    # 1. Prepare the data
    print("\n[Step 1/5] Preparing data...")
    train_ds, val_ds, _, class_names = make_datasets(
        image_size=tuple(config['image_size']),
        batch_size=config['batch_size'],
        seed=config['seed'],
        use_augmentation=config['use_augmentation']
    )
    num_classes = len(class_names)

    # 2. Build the model
    print("\n[Step 2/5] Building the model...")
    if config['model_type'] == 'custom':
        model = build_custom_cnn(
            input_shape=tuple(config['image_size']) + (3,),
            num_classes=num_classes
        )
    elif config['model_type'] == 'transfer':
        model = build_transfer_model(
            input_shape=tuple(config['image_size']) + (3,),
            num_classes=num_classes,
            backbone_name=config['backbone'],
            base_trainable=config['fine_tune']
        )
    else:
        raise ValueError("Invalid model type. Choose 'custom' or 'transfer'.")

    # 3. Compile the model
    print("\n[Step 3/5] Compiling the model...")
    model = get_compiled_model(model, lr=config['learning_rate'])
    model.summary()

    # 4. Set up callbacks and start training
    print("\n[Step 4/5] Training the model...")
    
    # Create directories for saving models and logs. 
    model_name = f"{config['model_type']}_{config['backbone']}" if config['model_type'] == 'transfer' else config['model_type']
    model_dir = ARTIFACTS_DIR / 'models'
    log_dir = ARTIFACTS_DIR / 'logs'
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks = [
        # ModelCheckpoint saves the model after every epoch.
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_dir / f'{model_name}_best.keras'),
            save_best_only=True,
            monitor='val_loss',
            verbose=1
        ),
        # EarlyStopping monitors the validation loss and stops training if it doesn't improve
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        # ReduceLROnPlateau reduces the learning rate when the validation loss has stopped improving.
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2, # new_lr = lr * factor
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
        # CSVLogger streams epoch results to a CSV file.
        tf.keras.callbacks.CSVLogger(str(log_dir / f'{model_name}_train_log.csv'))
    ]

    history = model.fit(
        train_ds,
        epochs=config['epochs'],
        validation_data=val_ds,
        callbacks=callbacks
    )

    # 5. Save the final results
    print("\n[Step 5/5] Saving final results...")
    model_final_path = model_dir / f'{model_name}_final.h5'
    model.save(model_final_path)
    print(f"Final model saved to: {model_final_path}")
    
    # Save the configuration.
    config_path = model_dir / f'{model_name}_config.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    print(f"Configuration file saved to: {config_path}")

    # Plot and save the training curves.
    plot_training_curves(history, model_name)
    
    print("\n--- Training process completed! ---")