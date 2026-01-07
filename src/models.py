import tensorflow as tf
from tensorflow.keras import layers, Model, applications

def build_custom_cnn(input_shape=(96, 96, 3), num_classes=3) -> Model:
    """
    Builds a custom CNN architecture from scratch.

    The architecture consists of two Conv-Pool blocks, followed by Dense layers.
    It utilizes Batch Normalization and Dropout for regularization to combat overfitting.

    Args:
        input_shape (tuple): The shape of the input images (H, W, C).
        num_classes (int): The number of output classes.

    Returns:
        tf.keras.Model: An uncompiled Keras model.
    """
    print(f"--- Building Custom CNN model for {num_classes} classes ---")

    inputs = layers.Input(shape=input_shape)

    x = layers.Rescaling(1./255)(inputs)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    # We increase the number of filters (from 32 to 64) to allow the network to learn more complex patterns from the features extracted by the previous block.
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Classifier (Fully Connected) part
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs, name='custom_cnn')
    print("--- Custom CNN built successfully ---")
    return model


def build_transfer_model(input_shape=(96, 96, 3), num_classes=3, 
                         backbone_name='ResNet50V2', base_trainable=False) -> Model:
    """
    Builds a model using Transfer Learning from a pre-trained backbone.

    Args:
        input_shape (tuple): The shape of the input images (H, W, C).
        num_classes (int): The number of output classes.
        backbone_name (str): The name of the backbone from tf.keras.applications.
                             Examples: 'MobileNetV2', 'ResNet50', 'VGG16'.
        base_trainable (bool): If True, "unfreezes" the backbone for fine-tuning.
                               If False, keeps the backbone frozen (feature extraction).

    Returns:
        tf.keras.Model: An uncompiled Keras model.
    """
    print(f"--- Building Transfer Learning model with backbone {backbone_name} ---")

    backbone_class = applications.ResNet50V2
    preprocess_input = applications.resnet_v2.preprocess_input

    backbone = backbone_class(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet' # `imagenet` specifies loading weights pre-trained on the ImageNet dataset.
    )
    
    # 2. Freeze or unfreeze the backbone
    backbone.trainable = base_trainable
    
    # 3. Build the new model "head"
    inputs = layers.Input(shape=input_shape)

    x = preprocess_input(inputs)

    x = backbone(x, training=base_trainable)
    
    # Add our own classifier layers.
    # GlobalAveragePooling2D is often preferred over Flatten after the convolutional base.
    # It averages each feature map, creating a single feature per map, which drastically
    # reduces the number of parameters and helps prevent overfitting.
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name=f'transfer_{backbone_name}')
    print(f"--- Transfer Learning model built successfully ---")
    return model


def get_compiled_model(model: Model, lr=1e-3) -> Model:
    """
    Compiles a Keras model with standard settings.

    Args:
        model (tf.keras.Model): The model to compile.
        lr (float): The learning rate for the optimizer.

    Returns:
        tf.keras.Model: The compiled model.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',  
        metrics=['accuracy']
    )
    return model