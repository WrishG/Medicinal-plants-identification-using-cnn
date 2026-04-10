# train.py
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import os

# 1️⃣ CONFIGC:\Users\wrish\Scenesolver\ML Projects here\Medicinal plants identification using cnn\Datasets\Split data
DATA_DIR      = r"C:\Users\wrish\Scenesolver\ML Projects here\Medicinal plants identification using cnn\Datasets\Split data"
IMG_SIZE      = 256
BATCH_SIZE    = 32
EPOCHS        = 50
NUM_CLASSES   = len(os.listdir(os.path.join(DATA_DIR, 'train')))

# 2️⃣ DATASETS
train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR,'train'),
    image_size=(IMG_SIZE,IMG_SIZE), batch_size=BATCH_SIZE)
val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR,'val'),
    image_size=(IMG_SIZE,IMG_SIZE), batch_size=BATCH_SIZE)
test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR,'test'),
    image_size=(IMG_SIZE,IMG_SIZE), batch_size=BATCH_SIZE)

# Prefetch & augment
AUTOTUNE = tf.data.AUTOTUNE
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
])
train_ds = train_ds.map(lambda x,y: (augment(x),y)).cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# 3️⃣ MODEL: EfficientNetB0 backbone + head
base = tf.keras.applications.EfficientNetB0(
    input_shape=(IMG_SIZE,IMG_SIZE,3),
    include_top=False, weights="imagenet")
base.trainable = False

inputs = layers.Input(shape=(IMG_SIZE,IMG_SIZE,3))
# EfficientNet automatically expects [0-255] inputs internally.
# Explicit rescaling to [0-1] actually decreases its performance by distorting inputs!
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs= layers.Dense(NUM_CLASSES, activation='softmax')(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'] # Removed AUC as it often errors with sparse categorical labels
)

# 4️⃣ CALLBACKS
ckpt_cb = callbacks.ModelCheckpoint(
    "best_model.h5", save_best_only=True, monitor="val_loss")
es_cb   = callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True)
rlr_cb  = callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=3)

# 5️⃣ TRAIN (Feature Extraction)
# Here we only train the new dense layer we added on top.
print("Starting Feature Extraction...")
history = model.fit(
    train_ds, epochs=EPOCHS,
    validation_data=val_ds,
    callbacks=[ckpt_cb, es_cb, rlr_cb]
)

# 6️⃣ FINE-TUNING (The secret to full accuracy!)
print("\nStarting Fine-Tuning phase...")
# Unfreeze the base model so its weights can be updated slightly
base.trainable = True

# Best practice: Keep BatchNormalization layers frozen during fine-tuning
for layer in base.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

# Recompile with a MUCH smaller learning rate so we don't wreck the pre-trained weights
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train again for a few more epochs
history_fine = model.fit(
    train_ds, epochs=15,
    validation_data=val_ds,
    callbacks=[ckpt_cb, es_cb, rlr_cb]
)

# 7️⃣ SAVE FINAL
model.save("final_model_finetuned.keras") # .keras is the modern extension
