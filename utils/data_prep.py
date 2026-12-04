import tensorflow as tf
import tensorflow_datasets as tfds

def preprocess_clf_image(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def load_stl10_classification_data(batch_size=64):
    print("Loading STL-10 labeled datasets for classification...")
    
    train_dataset = tfds.load('stl10', split='train', as_supervised=True)
    val_dataset = tfds.load('stl10', split='test[:2000]', as_supervised=True)
    test_dataset = tfds.load('stl10', split='test[2000:]', as_supervised=True)
    
    train_dataset = train_dataset.map(preprocess_clf_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset = val_dataset.map(preprocess_clf_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_dataset = test_dataset.map(preprocess_clf_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    train_dataset = train_dataset.shuffle(buffer_size=5000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_dataset = test_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    print("Classification data ready: 5000 train, 2000 val, 6000 test.")
    return train_dataset, val_dataset, test_dataset