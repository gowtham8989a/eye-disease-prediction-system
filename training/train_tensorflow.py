import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau, EarlyStopping
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from sklearn.preprocessing import label_binarize
import json
import warnings
import os

warnings.filterwarnings('ignore')

# ============================================================
# Custom checkpoint callback (clean & safe version)
# ============================================================
class CustomCheckpoint(Callback):
    def __init__(self, filepath, monitor='val_accuracy', mode='max', save_best_only=True, verbose=1, save_weights=True):
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.verbose = verbose
        self.save_weights = save_weights
        self.best = -np.inf if mode == 'max' else np.inf

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return

        is_better = (current > self.best) if self.mode == 'max' else (current < self.best)
        if is_better or not self.save_best_only:
            prev = 'N/A' if np.isinf(self.best) else f'{self.best:.5f}'
            if self.verbose > 0:
                print(f'\nEpoch {epoch+1}: {self.monitor} improved from {prev} to {current:.5f}, saving...')
            self.best = current
            if self.save_weights:
                self.model.save_weights(self.filepath)
            else:
                self.model.save(self.filepath, include_optimizer=False)

# ============================================================
# GPU setup
# ============================================================
print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ Using {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ No GPU found, using CPU")

# ============================================================
# Model creation
# ============================================================
def create_model(num_classes=4, input_shape=(300, 300, 3)):
    base_model = EfficientNetB3(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False  # freeze for initial training

    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs, outputs)
    return model

# ============================================================
# Data generators
# ============================================================
def create_data_generators(data_dir, batch_size=32, img_size=(300, 300)):
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.25,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        channel_shift_range=10.0,
        fill_mode='nearest'
    )

    val_test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'valid'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator

# ============================================================
# Visualization utilities
# ============================================================
def plot_training_history(history):
    train_acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    train_loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(train_acc) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_acc, 'b-', label='Training Accuracy', linewidth=2)
    plt.plot(epochs, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('accuracy_plot.png', dpi=300)
    plt.close()
    print('📈 Saved: accuracy_plot.png')

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('loss_plot.png', dpi=300)
    plt.close()
    print('📉 Saved: loss_plot.png')

def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.close()
    print('🧩 Saved: confusion_matrix.png')
    return cm

def plot_roc_curves(y_true, y_pred_proba, class_names, n_classes=4):
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'red', 'green', 'orange']

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i], lw=2, label=f'{class_names[i]} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=300)
    plt.close()
    print('💡 Saved: roc_curve.png')

# ============================================================
# Training logic
# ============================================================
def train_model(data_dir, num_epochs=20, batch_size=32, learning_rate=0.0001):
    if not os.path.exists(os.path.join(data_dir, "train")):
        raise FileNotFoundError(f"❌ Dataset not found: {os.path.join(data_dir, 'train')}")
    else:
        print(f"✅ Dataset verified: {data_dir}")

    print('\nCreating data generators...')
    train_gen, val_gen, test_gen = create_data_generators(data_dir, batch_size)
    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)

    print(f'\nClasses: {class_names}')
    print(f'Train samples: {train_gen.samples}')
    print(f'Validation samples: {val_gen.samples}')
    print(f'Test samples: {test_gen.samples}')

    print('\nBuilding model...')
    model = create_model(num_classes=num_classes)

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    checkpoint = CustomCheckpoint(filepath='best_eye_disease_weights.h5', monitor='val_accuracy', verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-7, verbose=1)
    early_stop = EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True, verbose=1)

    print(f'\n🚀 Starting training for {num_epochs} epochs...\n')
    history = model.fit(train_gen, epochs=num_epochs, validation_data=val_gen,
                        callbacks=[checkpoint, reduce_lr, early_stop], verbose=1)

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open('training_history.json', 'w') as f:
        json.dump(history_dict, f, indent=4)
    print('💾 Training history saved to training_history.json')

    print('\nGenerating training visualizations...')
    plot_training_history(history)

    print('\nSaving full model...')
    model.save('best_eye_disease_model.h5')
    print('✅ Model saved successfully!')

    print('\nEvaluating on test set...')
    test_loss, test_acc = model.evaluate(test_gen, verbose=1)
    steps = int(np.ceil(test_gen.samples / test_gen.batch_size))
    y_pred_proba = model.predict(test_gen, steps=steps, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_gen.classes

    print(f'\nTest Loss: {test_loss:.4f}')
    print(f'Test Accuracy: {test_acc:.4f}')
    print('\nClassification Report:')
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = plot_confusion_matrix(y_true, y_pred, class_names)
    plot_roc_curves(y_true, y_pred_proba, class_names, num_classes)

    test_results = {
        'test_loss': float(test_loss),
        'test_accuracy': float(test_acc),
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    }

    with open('test_results.json', 'w') as f:
        json.dump(test_results, f, indent=4)

    print('\n💾 Test results saved to test_results.json')
    print('\n✅ All plots and model saved successfully!\n')

    return model, history, test_results

# ============================================================
# Run training
# ============================================================
if __name__ == '__main__':
    data_directory = r"C:\Users\TARZO\Documents\New folder\eye\dataset"  # ✅ Your dataset path
    model, history, test_results = train_model(
        data_dir=data_directory,
        num_epochs=30,
        batch_size=32,
        learning_rate=0.0001
    )
