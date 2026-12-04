import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_compare(images, model, n_to_show=8):
    """
    Plots original images vs reconstructed images.
    """
    reconst_images = model.predict(images)

    fig = plt.figure(figsize=(15, 4))
    fig.subplots_adjust(left=0.05, bottom=0.05, right=0.95, top=0.95, hspace=0.1, wspace=0.1)

    for i in range(n_to_show):
        
        img = images[i]
        sub = fig.add_subplot(2, n_to_show, i + 1)
        sub.axis('off')
        sub.imshow(img)
        if i == 0:
            sub.set_title("Original", loc='left')

    for i in range(n_to_show):
        img = reconst_images[i]
        sub = fig.add_subplot(2, n_to_show, i + n_to_show + 1)
        sub.axis('off')
        sub.imshow(img)
        if i == 0:
            sub.set_title("Reconstructed", loc='left')

    plt.show()

def plot_ae_training(history, model_name="Undercomplete Autoencoder"):
    """
    Plots the training and validation Loss (MSE) .
    Matches the font, colors, and style of previous project functions.
    """
    loss = history.history.get('loss')
    val_loss = history.history.get('val_loss')
    
    epochs = range(1, len(loss) + 1)

    plt.figure(figsize=(10, 6))

    plt.plot(epochs, loss, 'b-', label='Training Loss (MSE)', linewidth=2)
    plt.plot(epochs, val_loss, 'r--', label='Validation Loss (MSE)', linewidth=2)

    plt.title(f'{model_name} - Training History', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (Mean Squared Error)', fontsize=12)
    plt.legend(loc='upper right')
    
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    plt.show()


def evaluate_reconstruction_accuracy(autoencoder, train_unlabeled_dataset, val_unlabeled_dataset):
    train_loss = autoencoder.evaluate(train_unlabeled_dataset, verbose=0)
    val_loss = autoencoder.evaluate(val_unlabeled_dataset, verbose=0)

    train_pixel_error = np.sqrt(train_loss)
    val_pixel_error = np.sqrt(val_loss)

    train_error_pct = train_pixel_error * 100
    val_error_pct = val_pixel_error * 100

    train_accuracy = 100 - train_error_pct
    val_accuracy = 100 - val_error_pct

    # 4. Print the final results nicely
    print("\n--- RECONSTRUCTION ACCURACY ---")
    print(f"Training Accuracy:   {train_accuracy:.2f}% ")
    print(f"Validation Accuracy: {val_accuracy:.2f}% ")
    
    return train_accuracy, val_accuracy