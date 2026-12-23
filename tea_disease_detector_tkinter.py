import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import torch
import os
import sys
from datetime import datetime
import threading

print("Using Tkinter version of Tea Disease Detection System")

# Add project root directory to path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from models.model_utils import load_trained_model
from utils.data_loader import get_data_transforms


class TeaDiseaseDetectorTkinter:
    def __init__(self, root):
        self.root = root
        self.root.title("Tea Disease Detection System v1.0 - Tkinter Version")
        self.root.geometry("1200x800")  # Increase window size

        self.model = None
        self.transform = None
        self.class_names = ['Healthy leaf', 'Tea aglae leaf spot', 'Tea bud blight',
                            'Tea cercospora scab', 'Tea grey blight', 'Tea leaf blight']

        self.setup_ui()
        self.load_model()

    def setup_ui(self):
        """Setup interface"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Title
        title_label = ttk.Label(main_frame, text="🍃 Tea Disease Intelligent Detection System",
                                font=("Arial", 18, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=15)

        # Left image area
        left_frame = ttk.LabelFrame(main_frame, text="Image Preview", padding="15")
        left_frame.grid(row=1, column=0, padx=10, pady=10, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Create Canvas for image display, supports larger image display
        self.image_canvas = tk.Canvas(left_frame, width=500, height=400,  # Increase display area
                                      bg="white", relief="solid", bd=1)
        self.image_canvas.grid(row=0, column=0, padx=10, pady=10)

        # Add hint text on Canvas
        self.canvas_text = self.image_canvas.create_text(250, 200,
                                                         text="Please select a tea leaf image",
                                                         fill="gray",
                                                         font=("Arial", 12))

        # Button frame
        button_frame = ttk.Frame(left_frame)
        button_frame.grid(row=1, column=0, pady=15)

        self.select_btn = ttk.Button(button_frame, text="Select Image",
                                     command=self.select_image,
                                     style="Accent.TButton")
        self.select_btn.pack(side=tk.LEFT, padx=8)

        # Right result area
        right_frame = ttk.LabelFrame(main_frame, text="Detection Results", padding="15")
        right_frame.grid(row=1, column=1, padx=10, pady=10, sticky=(tk.N, tk.S, tk.E, tk.W))

        # Detection result
        result_frame = ttk.LabelFrame(right_frame, text="Detection Result", padding="8")
        result_frame.pack(fill=tk.X, pady=8)

        self.result_text = tk.Text(result_frame, width=35, height=4,
                                   font=("Arial", 11), wrap=tk.WORD)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # Confidence
        confidence_frame = ttk.LabelFrame(right_frame, text="Confidence", padding="8")
        confidence_frame.pack(fill=tk.X, pady=8)

        self.confidence_var = tk.StringVar(value="0%")
        self.confidence_bar = ttk.Progressbar(confidence_frame, length=250,
                                              style="Horizontal.TProgressbar")
        self.confidence_bar.pack(fill=tk.X, pady=8)

        confidence_label = ttk.Label(confidence_frame, textvariable=self.confidence_var,
                                     font=("Arial", 12, "bold"))
        confidence_label.pack()

        # Detailed probability
        detail_frame = ttk.LabelFrame(right_frame, text="Detailed Probability", padding="8")
        detail_frame.pack(fill=tk.BOTH, expand=True, pady=8)

        # Create text box and scrollbar for detailed probability
        detail_container = ttk.Frame(detail_frame)
        detail_container.pack(fill=tk.BOTH, expand=True)

        self.detail_text = tk.Text(detail_container, width=35, height=10,
                                   font=("Arial", 10), wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(detail_container, orient="vertical",
                                  command=self.detail_text.yview)
        self.detail_text.configure(yscrollcommand=scrollbar.set)

        self.detail_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Prevention advice
        advice_frame = ttk.LabelFrame(right_frame, text="Prevention Advice", padding="8")
        advice_frame.pack(fill=tk.BOTH, expand=True, pady=8)

        # Create text box and scrollbar for prevention advice
        advice_container = ttk.Frame(advice_frame)
        advice_container.pack(fill=tk.BOTH, expand=True)

        self.advice_text = tk.Text(advice_container, width=35, height=8,
                                   font=("Arial", 10), wrap=tk.WORD)
        advice_scrollbar = ttk.Scrollbar(advice_container, orient="vertical",
                                         command=self.advice_text.yview)
        self.advice_text.configure(yscrollcommand=advice_scrollbar.set)

        self.advice_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        advice_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Status bar
        self.status_var = tk.StringVar(value="Ready - Please select an image")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var,
                               relief="sunken", padding=(5, 2))
        status_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        # Configure weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=2)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        left_frame.columnconfigure(0, weight=1)
        left_frame.rowconfigure(0, weight=1)
        right_frame.columnconfigure(0, weight=1)
        right_frame.rowconfigure(0, weight=1)

    def load_model(self):
        """Load model (offline, no ImageNet download; architecture read from checkpoint)"""
        try:
            self.status_var.set("Loading model...")
            self.root.update()

            # Must match the val/test transform used in training (utils/data_loader.py)
            from torchvision import transforms
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

            candidates = [os.path.join(PROJECT_DIR, p) for p in ('compressed_model.pth', 'best_model.pth')]
            model_path = next((p for p in candidates if os.path.exists(p)), None)
            if model_path is None:
                raise FileNotFoundError("compressed_model.pth / best_model.pth not found - please train the model first")

            self.model, _ = load_trained_model(model_path, device='cpu')
            self.status_var.set(f"Model loaded successfully: {os.path.basename(model_path)}")

        except Exception as e:
            self.model = None
            messagebox.showerror("Error", f"Model loading failed: {str(e)}")
            self.status_var.set("Model loading failed")

    def select_image(self):
        """Select image"""
        file_path = filedialog.askopenfilename(
            title="Select Tea Leaf Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )

        if file_path:
            self.process_image(file_path)

    def process_image(self, image_path):
        """Process image"""
        try:
            # Display image - use larger size
            image = Image.open(image_path)

            # Calculate size suitable for Canvas, maintain aspect ratio
            canvas_width = 500
            canvas_height = 400

            # Calculate scale ratio
            img_width, img_height = image.size
            scale = min(canvas_width / img_width, canvas_height / img_height)
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)

            # Resize image
            resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(resized_image)

            # Clear old content on Canvas
            self.image_canvas.delete("all")

            # Display image at center of Canvas
            x = (canvas_width - new_width) // 2
            y = (canvas_height - new_height) // 2
            self.image_canvas.create_image(x, y, anchor=tk.NW, image=photo)

            # Keep image reference
            self.image_canvas.image = photo

            # Start prediction
            self.start_prediction(image_path)

        except Exception as e:
            messagebox.showerror("Error", f"Image processing failed: {str(e)}")

    def start_prediction(self, image_path):
        """Start prediction"""
        if self.model is None:
            messagebox.showerror("Error", "Model is not loaded - cannot run detection")
            return
        self.status_var.set("Analyzing image...")
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Analyzing...")
        self.detail_text.delete(1.0, tk.END)
        self.advice_text.delete(1.0, tk.END)
        self.confidence_bar['value'] = 0
        self.confidence_var.set("0%")

        # Predict in new thread
        thread = threading.Thread(target=self.predict, args=(image_path,))
        thread.daemon = True
        thread.start()

    def predict(self, image_path):
        """Perform prediction"""
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(image).unsqueeze(0)

            # Predict
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                predicted_class_idx = torch.argmax(outputs[0]).item()
                confidence = probabilities[predicted_class_idx].item()

            predicted_class = self.class_names[predicted_class_idx]

            # Update UI in main thread
            self.root.after(0, self.update_results, predicted_class, confidence, probabilities)

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Prediction failed: {str(e)}"))
            self.root.after(0, lambda: self.status_var.set("Prediction failed"))

    def update_results(self, predicted_class, confidence, probabilities):
        """Update results"""
        # Update result text
        result_text = f"Detection Result: {predicted_class}\n"
        result_text += f"Confidence: {confidence:.3f}\n"
        result_text += f"Detection Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, result_text)

        # Update confidence
        self.confidence_bar['value'] = confidence * 100
        self.confidence_var.set(f"{confidence * 100:.1f}%")

        # Update detailed probability
        detail_text = "Probability for each class:\n\n"
        for i, class_name in enumerate(self.class_names):
            prob = probabilities[i].item()
            bar_length = int(prob * 20)
            bar = "█" * bar_length + "░" * (20 - bar_length)
            detail_text += f"{class_name}:\n{prob:.3f} {bar}\n\n"

        self.detail_text.delete(1.0, tk.END)
        self.detail_text.insert(tk.END, detail_text)

        # Update prevention advice
        self.update_advice(predicted_class)

        self.status_var.set(f"Detection completed: {predicted_class}")

    def update_advice(self, disease_class):
        """Update prevention advice"""
        advice_dict = {
            "Healthy leaf": "✅ Plant is healthy, continue good management\n\nRecommended measures:\n• Regularly check leaf condition\n• Maintain proper fertilization and irrigation\n• Watch for early symptoms of pests and diseases",
            "Tea aglae leaf spot": "🟡 Algae leaf spot detected\n\nPrevention advice:\n• Remove diseased leaves promptly to reduce pathogen\n• Spray with Bordeaux mixture (1:1:100)\n• Improve tea garden ventilation and light conditions\n• Avoid excessive dense planting",
            "Tea bud blight": "🟠 Tea bud blight detected\n\nPrevention advice:\n• Spray 50% carbendazim wettable powder 800x solution\n• Control field humidity, avoid waterlogging\n• Implement crop rotation to reduce continuous cropping problems\n• Strengthen fertilizer and water management to improve disease resistance",
            "Tea grey blight": "🔴 Tea grey blight detected\n\nUrgent prevention advice:\n• Immediately use 70% thiophanate-methyl wettable powder 1000x solution\n• Strengthen fertilizer and water management to enhance tree vigor\n• Isolate severely diseased plants promptly to prevent spread\n• Clean up garden in winter to reduce overwintering pathogens",
        }

        default_advice = "💡 Please consult professional agricultural technicians for specific prevention plans.\n\nGeneral advice:\n• Remove diseased leaves promptly\n• Reasonable fertilization and irrigation\n• Improve ventilation conditions\n• Regular disease monitoring"

        advice = advice_dict.get(disease_class, default_advice)
        self.advice_text.delete(1.0, tk.END)
        self.advice_text.insert(tk.END, advice)


def main():
    """Main function"""
    root = tk.Tk()

    # Set theme style
    style = ttk.Style()
    style.theme_use('clam')  # Use clam theme for better display

    app = TeaDiseaseDetectorTkinter(root)
    root.mainloop()


if __name__ == "__main__":
    main()
