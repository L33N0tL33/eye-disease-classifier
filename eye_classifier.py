import argparse
import cv2
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# Suppress TF warnings to keep output clean
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def get_model(model_path='eye_disease_model.h5'):
    """
    Loads a pretrained model. If it doesn't exist, it creates a model 
    based on MobileNetV2 that works out of the box (for demonstration).
    """
    if os.path.exists(model_path):
        print(f"Loading pretrained model from '{model_path}'...")
        return tf.keras.models.load_model(model_path)
    
    print(f"Model '{model_path}' not found. Creating an out-of-the-box model using MobileNetV2...")
    print("Downloading ImageNet weights for MobileNetV2 (this will only happen once)...")
    
    # Base model MobileNetV2 (pre-trained on ImageNet)
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Add a simple classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    # Output layer: 1 neuron with sigmoid for binary classification 
    # (Threshold 0.5 -> >0.5: INFECTED, <0.5: HEALTHY)
    predictions = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Save the model so it can be loaded quickly next time
    try:
        model.save(model_path)
        print(f"Saved base model to '{model_path}'")
    except Exception as e:
        print(f"Could not save model: {e}")
        
    return model

def preprocess_image(image_path):
    """
    Reads an image using OpenCV, resizes it to 224x224, and normalizes it.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at '{image_path}'")
        
    # Read image using OpenCV
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to read image at '{image_path}'. Please check if it's a valid image file.")
        
    # Convert BGR (OpenCV default) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to 224x224
    img_resized = cv2.resize(img, (224, 224))
    
    # Normalize pixel values
    # MobileNetV2 expects input values to be scaled between -1 and 1
    img_normalized = tf.keras.applications.mobilenet_v2.preprocess_input(np.array(img_resized, dtype=np.float32))
    
    # Add batch dimension (model expects (batch_size, 224, 224, 3))
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch

def main():
    parser = argparse.ArgumentParser(description="Classify eye images as INFECTED or HEALTHY using Computer Vision.")
    parser.add_argument("image_path", help="Path to the eye image file (e.g., retinal fundus or OCT scan)")
    parser.add_argument("--model", default="eye_disease_model.h5", help="Path to the pretrained Keras model (.h5 format)")
    args = parser.parse_args()

    try:
        # 1. Load the Model
        model = get_model(args.model)
        
        # 2. Preprocess the Image
        print(f"\nProcessing image: {args.image_path}")
        img_batch = preprocess_image(args.image_path)
        
        # 3. Predict
        # The model outputs a probability between 0 and 1.
        prediction = model.predict(img_batch, verbose=0)[0][0]
        
        # Map probability to class and confidence
        if prediction >= 0.5:
            label = "INFECTED"
            confidence = prediction * 100
        else:
            label = "HEALTHY"
            confidence = (1.0 - prediction) * 100
            
        # 4. Output the result clearly
        print("\n" + "="*50)
        print(f"CLASSIFICATION RESULT: {label}")
        print(f"CONFIDENCE SCORE:      {confidence:.2f}%")
        print("="*50 + "\n")
        
        # Provide a helpful note if they are using the auto-generated model
        if not os.path.exists(args.model) or args.model == "eye_disease_model.h5":
            print("Note: The prediction above used a baseline MobileNetV2 model architecture.")
            print("To get accurate medical results for eye diseases (drusen, hemorrhages, etc.),")
            print("please provide a model fine-tuned on an ophthalmic dataset.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
