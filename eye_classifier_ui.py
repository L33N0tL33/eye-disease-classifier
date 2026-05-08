import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
import threading

class EyeClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Eye Disease Classifier (Hugging Face)")
        self.root.geometry("550x650")
        self.root.configure(bg="#f4f4f9")
        
        self.pipeline = None
        self.current_img = None
        
        self.setup_ui()
        
        # Load the model asynchronously after UI draws
        self.root.after(100, self.load_model_ui)
        
    def setup_ui(self):
        # Title
        self.title_label = tk.Label(self.root, text="Eye Disease Classifier", font=("Helvetica", 20, "bold"), bg="#f4f4f9", fg="#333333")
        self.title_label.pack(pady=20)
        
        # Canvas for Image
        self.canvas = tk.Canvas(self.root, width=300, height=300, bg="#e0e0e0", relief="ridge", bd=2)
        self.canvas.pack(pady=10)
        self.canvas.create_text(150, 150, text="No Image Selected", fill="#888888", font=("Helvetica", 12))
        self.image_on_canvas = None
        
        # Upload Button
        self.upload_btn = tk.Button(self.root, text="Upload Eye Scan", font=("Helvetica", 12, "bold"), 
                                    command=self.upload_image, bg="#4CAF50", fg="white", 
                                    activebackground="#45a049", activeforeground="white",
                                    padx=20, pady=10, relief="flat", cursor="hand2", state=tk.DISABLED)
        self.upload_btn.pack(pady=20)
        
        # Results
        self.result_label = tk.Label(self.root, text="Downloading Medical AI Model...", font=("Helvetica", 14), bg="#f4f4f9", fg="#555555")
        self.result_label.pack(pady=5)
        
        self.confidence_label = tk.Label(self.root, text="(This might take a minute the first time)", font=("Helvetica", 12), bg="#f4f4f9", fg="#777777")
        self.confidence_label.pack(pady=5)
        
        # Status Bar
        self.status_var = tk.StringVar()
        self.status_var.set("Initializing Hugging Face Transformers...")
        self.status_bar = tk.Label(self.root, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor=tk.W, bg="#ffffff")
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _load_model_thread(self):
        try:
            # We import here so it doesn't block the UI thread during startup
            from transformers import pipeline, AutoImageProcessor
            
            # Use a robust Vision Transformer (ViT) fine-tuned for Diabetic Retinopathy
            model_name = "Kontawat/vit-diabetic-retinopathy-classification"
            processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
            self.pipeline = pipeline("image-classification", model=model_name, image_processor=processor)
            
            self.root.after(0, self._model_loaded_success)
        except Exception as e:
            self.root.after(0, lambda err=str(e): self._model_loaded_failure(err))

    def load_model_ui(self):
        # Start a background thread to download/load the AI model
        threading.Thread(target=self._load_model_thread, daemon=True).start()
        
    def _model_loaded_success(self):
        self.status_var.set("Ready. Pretrained Medical Model Loaded.")
        self.result_label.config(text="Awaiting Image...", fg="#555555")
        self.confidence_label.config(text="")
        self.upload_btn.config(state=tk.NORMAL)

    def _model_loaded_failure(self, error):
        messagebox.showerror("Model Error", f"Failed to load Hugging Face model:\n{error}")
        self.status_var.set("Failed to load model.")
        self.result_label.config(text="Error loading model.", fg="red")
            
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an Eye Scan Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_path:
            return
            
        self.display_image(file_path)
        self.classify_image()
        
    def display_image(self, file_path):
        try:
            img = Image.open(file_path).convert("RGB")
            # Resize for UI
            img_resize = img.resize((300, 300), Image.Resampling.LANCZOS)
            self.tk_image = ImageTk.PhotoImage(img_resize)
            self.current_img = img # Save raw image for classification
            
            if self.image_on_canvas is None:
                self.canvas.delete("all")
                self.image_on_canvas = self.canvas.create_image(150, 150, image=self.tk_image)
            else:
                self.canvas.itemconfig(self.image_on_canvas, image=self.tk_image)
        except Exception as e:
            messagebox.showerror("Image Error", f"Could not load image: {e}")
            
    def classify_image(self):
        if self.pipeline is None:
            messagebox.showerror("Error", "Model is not loaded.")
            return
            
        if self.current_img is None:
            return
            
        try:
            self.result_label.config(text="Classifying...", fg="#555555")
            self.confidence_label.config(text="")
            self.status_var.set("Processing image with Vision Transformer...")
            self.root.update()
            
            # Let the Hugging Face pipeline handle preprocessing automatically!
            predictions = self.pipeline(self.current_img)
            
            # The pipeline returns a list of dictionaries sorted by score
            top_pred = predictions[0]
            label = top_pred['label'].upper()
            confidence = top_pred['score'] * 100
            
            # Map standard DR labels to INFECTED/HEALTHY
            if "NORMAL" in label or "NO_DR" in label or "HEALTHY" in label or label == "0" or label == "LABEL_0":
                display_label = "HEALTHY"
                color = "#388E3C" # Green
            else:
                # E.g., "MILD", "MODERATE", "SEVERE", "PROLIFERATIVE" DR or "1", "2"
                display_label = f"INFECTED\n({label})"
                color = "#D32F2F" # Red
                
            self.result_label.config(text=f"{display_label}", fg=color, font=("Helvetica", 16, "bold"))
            self.confidence_label.config(text=f"Confidence: {confidence:.2f}%")
            self.status_var.set("Classification complete.")
            
        except Exception as e:
            messagebox.showerror("Processing Error", f"Error processing image: {e}")
            self.status_var.set("Error during classification.")

if __name__ == "__main__":
    root = tk.Tk()
    app = EyeClassifierApp(root)
    root.mainloop()
