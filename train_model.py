import os
import json
import kaggle
import zipfile
import shutil
import tensorflow as tf
from PIL import Image 

# --- project setup ---
# define file paths and names so we don't have to type them out everywhere.
DATASET_KAGGLE_ID = 'dionisiusdh/indonesian-batik-motifs'
RAW_ZIP_FILE = 'indonesian-batik-motifs.zip'
FINAL_DATASET_DIR = 'dataset'
MODEL_OUTPUT_PATH = 'batik_classifier_model.keras'
CLASS_NAMES_OUTPUT_PATH = 'class_names.json'

print("--- starting the training script ---")


# --- get the dataset ready ---

def sanitize_dataset(dataset_dir):
    # go through the dataset folder and remove any bad or corrupted files.
    # this stops the training from crashing later.
    print(f"\n--- checking for bad files in '{dataset_dir}'... ---")
    removed_count = 0
    for class_folder in os.listdir(dataset_dir):
        class_path = os.path.join(dataset_dir, class_folder)
        if not os.path.isdir(class_path):
            continue
        
        for filename in os.listdir(class_path):
            filepath = os.path.join(class_path, filename)
            try:
                # try to open the image. if it fails, it's a bad file.
                with Image.open(filepath) as img:
                    img.verify()
            except Exception:
                # if it fails, delete it.
                print(f"  -> found a bad file, removing: {filepath}")
                os.remove(filepath)
                removed_count += 1
    
    if removed_count > 0:
        print(f"--> done. removed {removed_count} bad files.")
    else:
        print("--> done. no bad files found.")


print(f"\n--- looking for the '{FINAL_DATASET_DIR}' folder... ---")

# check if we already have the dataset folder.
if not os.path.exists(FINAL_DATASET_DIR):
    print(f"--> couldn't find it. downloading from kaggle...")
    try:
        kaggle.api.dataset_download_files(DATASET_KAGGLE_ID, path='.', unzip=False)
        
        print(f"--> unzipping '{RAW_ZIP_FILE}'...")
        with zipfile.ZipFile(RAW_ZIP_FILE, 'r') as zip_ref:
            zip_ref.extractall('.')
        
        # delete the .zip file to save space.
        os.remove(RAW_ZIP_FILE)
        print("--> unzipped.")

        # organize all the unzipped folders into one 'dataset' folder.
        print(f"--> organizing files into '{FINAL_DATASET_DIR}'...")
        os.makedirs(FINAL_DATASET_DIR, exist_ok=True)
        
        all_items = os.listdir('.')
        moved_count = 0
        for item in all_items:
            if os.path.isdir(item) and item.startswith('batik-'):
                shutil.move(item, os.path.join(FINAL_DATASET_DIR, item))
                moved_count += 1
        
        print(f"--> moved {moved_count} folders.")

    except Exception as e:
        print(f"--> something went wrong during download: {e}")
        exit()
else:
    print(f"--> found it. skipping download.")

# run the function to clean up the dataset.
sanitize_dataset(FINAL_DATASET_DIR)


# --- load data with tensorflow ---
print("\n--- loading images for training... ---")

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

try:
    # load all images from the dataset folder.
    full_dataset = tf.keras.utils.image_dataset_from_directory(
        FINAL_DATASET_DIR,
        shuffle=True,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )
except Exception as e:
    print(f"--> error loading data: {e}")
    exit()

# get the names of the classes from the folder names.
class_names = full_dataset.class_names
print("--> classes found:", class_names)

# split data: 80% for training, 20% for validation.
dataset_size = tf.data.experimental.cardinality(full_dataset).numpy()
train_size = int(0.8 * dataset_size)
val_size = dataset_size - train_size

train_dataset = full_dataset.take(train_size)
val_dataset = full_dataset.skip(train_size)

print(f"--> using {train_size} batches for training, {val_size} for validation.")

# speed up training by caching data in memory.
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

print("--> data loaded.")


# --- build the model ---
print("\n--- building the ai model... ---")

# this layer randomly flips/rotates images to make the model better at generalizing.
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
])

inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
x = data_augmentation(inputs)

# use a pre-trained model (mobilenetv2) as a base. this is called transfer learning.
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMAGE_SIZE + (3,),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # freeze the base model's weights.

# add our own layers on top of the base model.
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x) # helps prevent overfitting.
outputs = tf.keras.layers.Dense(len(class_names), activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

# compile the model.
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

model.summary()
print("--> model built.")


# --- train the model ---
print("\n--- starting training... ---")

EPOCHS = 15
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

print("--> training complete.")


# --- save everything ---
print("\n--- saving the final model and class names... ---")

# save the trained model.
model.save(MODEL_OUTPUT_PATH)
print(f"--> model saved to '{MODEL_OUTPUT_PATH}'")

# save the class names to a json file.
with open(CLASS_NAMES_OUTPUT_PATH, 'w') as f:
    json.dump(class_names, f)
print(f"--> class names saved to '{CLASS_NAMES_OUTPUT_PATH}'")

print("\nall done! you can now run main.py.")
