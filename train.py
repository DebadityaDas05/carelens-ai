import tensorflow as tf
from model import build_model

train_dir = "dataset/train"
val_dir = "dataset/val"

train_data = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    image_size=(224,224),
    batch_size=32
)

val_data = tf.keras.preprocessing.image_dataset_from_directory(
    val_dir,
    image_size=(224,224),
    batch_size=32
)

model = build_model()

model.fit(train_data, validation_data=val_data, epochs=5)

model.save("model/carelens_model.h5")
