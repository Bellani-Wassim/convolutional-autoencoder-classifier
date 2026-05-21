import tensorflow as tf
import tensorflow_datasets as tfds

def preprocess_clf_image(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def load_stl10_classification_data(batch_size=64):
    print("Loading STL-10 labeled datasets for classification...")
    dataset, info = tfds.load('stl10', with_info=True, as_supervised=True)
    
    train_dataset = dataset['train']
    test_full = dataset['test'] 
    
    test_full = test_full.shuffle(buffer_size=8000, seed=42)
    val_dataset = test_full.take(2000)
    test_dataset = test_full.skip(2000)
    
    train_dataset = train_dataset.map(preprocess_clf_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset = val_dataset.map(preprocess_clf_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_dataset = test_dataset.map(preprocess_clf_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    train_dataset = train_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_dataset = test_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    print("Classification data ready: 5000 train, 2000 val, 6000 test.")
    return train_dataset, val_dataset, test_dataset


def preprocess_ae_image(image, label, target_size=(96, 96)):
    """
    Standardizes image size and normalizes pixel values.
    Returns (image, image) for autoencoder reconstruction.
    """
    # Standardize image size: Ensure all images are explicitly resized
    image = tf.image.resize(image, target_size)
    
    # Normalize values: Cast to float32 and scale to [0, 1] range
    image = tf.cast(image, tf.float32) / 255.0
    
    # RETURN (INPUT, TARGET). For autoencoders, the target is the input itself.
    # We ignore the categorical 'label' because this is an unsupervised learning task.
    return image, image

def load_stl10_unlabeled_data(num_train=15000, num_val=3750, batch_size=32):
    """
    Loads STL-10's massive unlabeled split, creates a custom-sized training 
    and validation split based on parameters, applies preprocessing, 
    and returns batched tf.data.Dataset objects for unsupervised learning.
    """
    print("Downloading and loading STL-10 dataset (unlabeled pool)...")
    dataset, info = tfds.load('stl10', with_info=True, as_supervised=True)
    
    # Use the massive 100k unlabeled split for autoencoder training pool
    unlabelled_pool = dataset['unlabelled']
    
    # Ensure we don't ask for more than the 100,000 images available
    max_available = info.splits['unlabelled'].num_examples
    if num_train + num_val > max_available:
        raise ValueError(f"Requested {num_train + num_val} images, but only {max_available} are available in the unlabelled pool.")
    
    # Shuffle the pool so we get a random assortment every time we slice
    unlabelled_pool = unlabelled_pool.shuffle(buffer_size=10000, seed=42)
    
    # We take the total required subset size to ensure a fixed split between training and validation sets. 
    total_images = num_train + num_val
    full_subset = unlabelled_pool.take(total_images)

    # Split the fixed subset into validation and training sets.
    val_dataset = full_subset.take(num_val)
    train_dataset = full_subset.skip(num_val).take(num_train)
    

    print(f"Dataset split configured: {num_train} training, {num_val} validation.")

    # Apply the preprocessing function to all datasets
    train_dataset = train_dataset.map(preprocess_ae_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset = val_dataset.map(preprocess_ae_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Batch the datasets and prefetch them to optimize GPU memory loading
    train_dataset = train_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    print("Data preprocessing complete!")
    return train_dataset, val_dataset