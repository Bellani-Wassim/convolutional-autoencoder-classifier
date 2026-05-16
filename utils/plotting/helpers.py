import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_compare(images, model, n_to_show=8):
    """
    Plots original images vs reconstructed images.
    """
    # Get reconstructions from the full autoencoder
    reconst_images = model.predict(images)

    fig = plt.figure(figsize=(15, 4))
    fig.subplots_adjust(left=0.05, bottom=0.05, right=0.95, top=0.95, hspace=0.1, wspace=0.1)

    for i in range(n_to_show):
        # Plot Original
        img = images[i]
        sub = fig.add_subplot(2, n_to_show, i + 1)
        sub.axis('off')
        sub.imshow(img)
        if i == 0:
            sub.set_title("Original", loc='left')

    for i in range(n_to_show):
        # Plot Reconstruction
        img = reconst_images[i]
        sub = fig.add_subplot(2, n_to_show, i + n_to_show + 1)
        sub.axis('off')
        sub.imshow(img)
        if i == 0:
            sub.set_title("Reconstructed", loc='left')

    plt.show()

def plot_ae_training(history, model_name="Undercomplete Autoencoder"):
    """
    Plots the training and validation Loss (MSE) for the autoencoder.
    Matches the font, colors, and style of previous project functions.
    """
    # Extract data from the history object
    loss = history.history.get('loss')
    val_loss = history.history.get('val_loss')
    
    # Define the number of epochs
    epochs = range(1, len(loss) + 1)

    # Create the figure
    plt.figure(figsize=(10, 6))

    # Plot Training and Validation Loss
    plt.plot(epochs, loss, 'b-', label='Training Loss (MSE)', linewidth=2)
    plt.plot(epochs, val_loss, 'r--', label='Validation Loss (MSE)', linewidth=2)

    # Styling and Titles
    plt.title(f'{model_name} - Training History', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss (Mean Squared Error)', fontsize=12)
    plt.legend(loc='upper right')
    
    # Grid matching your previous styles
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    plt.show()

def plot_training_history(history, model_name="Model"):
    """
    Plots the training and validation loss & accuracy curves side-by-side.
    """
    # Extract data from the history object
    acc = history.history.get('accuracy')
    val_acc = history.history.get('val_accuracy')
    loss = history.history.get('loss')
    val_loss = history.history.get('val_loss')
    
    # Define the number of epochs
    epochs = range(1, len(acc) + 1)

    # Create a figure with two subplots side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 1. Plot Accuracy
    ax1.plot(epochs, acc, 'b-', label='Training Accuracy', linewidth=2)
    ax1.plot(epochs, val_acc, 'r--', label='Validation Accuracy', linewidth=2)
    ax1.set_title(f'{model_name} - Accuracy', fontsize=14)
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle=':', alpha=0.7)

    # 2. Plot Loss
    ax2.plot(epochs, loss, 'b-', label='Training Loss', linewidth=2)
    ax2.plot(epochs, val_loss, 'r--', label='Validation Loss', linewidth=2)
    ax2.set_title(f'{model_name} - Loss', fontsize=14)
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names):
    if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    if not isinstance(y_true, np.ndarray):
        y_true = np.array(y_true)

    cm = confusion_matrix(y_true, y_pred)
    
    # --- 1. Calculate Class Accuracy Ranking ---
    class_accuracies = []
    for i in range(len(class_names)):
        total_samples = np.sum(cm[i, :])
        correct_samples = cm[i, i]
        acc = (correct_samples / total_samples) * 100 if total_samples > 0 else 0
        class_accuracies.append((class_names[i], acc))
    
    # Sort by accuracy (Best to Worst)
    class_accuracies.sort(key=lambda x: x[1], reverse=True)

    print("\nClass Accuracy Ranking (Best to Worst):")
    for idx, (name, acc) in enumerate(class_accuracies, 1):
        print(f" {idx:2}. {name:<10} : {acc:.1f}%")

    # --- 2. Identify Top 20 Worst Mismatches ---
    mismatches = []
    for i in range(len(class_names)): # True Class
        for j in range(len(class_names)): # Predicted Class
            if i != j: # Only look at mistakes
                mismatches.append({
                    'true': class_names[i],
                    'pred': class_names[j],
                    'count': cm[i, j]
                })
    
    # Sort by count
    mismatches.sort(key=lambda x: x['count'], reverse=True)

    print("\nTop 20 Worst Mismatches (True Class -> Predicted As):")
    for m in mismatches[:20]:
        print(f" - {m['true']:<10} mistaken for {m['pred']:<10} : {m['count']} times")

    # --- 3. Plotting the Matrix ---
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                linewidths=.5, cbar_kws={"shrink": .75})
    
    plt.title('Confusion Matrix: STL-10 Validation Set', fontsize=16, pad=15)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()