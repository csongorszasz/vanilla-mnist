from PIL import Image, ImageDraw
from io import BytesIO
import tkinter as tk
from vanillamnist.nn.lenet1 import LeNet1
import click
from vanillamnist import BEST_MODEL_PATH, NetworkStateManager, State
import numpy as np

class Canvas:
    def __init__(self, root, width=600, height=600, brush_size=30, model_path=None, debug=False):
        self.root = root
        self.width = width
        self.height = height
        self.brush_size = brush_size
        
        # Track last position for interpolation
        self.last_x = None
        self.last_y = None
        
        # Create prediction bar at the top
        self.prediction_frame = tk.Frame(root, bg='black', height=60)
        self.prediction_frame.pack(fill=tk.X, padx=0, pady=0)
        self.prediction_frame.pack_propagate(False)

        # Create digit labels (0-9)
        self.digit_labels = []
        for i in range(10):
            label = tk.Label(
                self.prediction_frame,
                text=str(i),
                font=('Arial', 36),
                bg='black',
                fg='#0f0f0f',
                width=1,
                height=1,
                relief=tk.SOLID,
                borderwidth=0
            )
            label.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=0)
            self.digit_labels.append(label)

        # Create canvas
        self.canvas = tk.Canvas(root, width=width, height=height, bg='black', highlightthickness=0)
        self.canvas.pack()
        
        # Create PIL Image for drawing
        self.image = Image.new('L', (width, height), 'black')
        self.draw = ImageDraw.Draw(self.image)
        
        # Add instruction text in the middle
        self.instruction_text = self.canvas.create_text(
            width // 2, 
            height // 2, 
            text='Draw a digit',
            font=('Arial', 36), 
            fill='#404040'
        )

        # Bind mouse events
        self.canvas.bind('<ButtonPress-1>', self.start_paint)
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<ButtonRelease-1>', self.on_release)
        
        # Add buttons
        button_frame = tk.Frame(root)
        button_frame.pack(fill=tk.X)
        tk.Button(button_frame, text='Clear', command=self.clear, bg='#1a1a1a', fg='white', borderwidth=0, highlightthickness=0).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.net = LeNet1.from_pickle(model_path=model_path or BEST_MODEL_PATH)
        self.debug = debug

    def start_paint(self, event):
        # Remove instruction text on first draw
        if self.instruction_text:
            self.canvas.delete(self.instruction_text)
            self.instruction_text = None

        self.last_x = event.x
        self.last_y = event.y
        
        # Draw dot at click position
        x, y = event.x, event.y
        r = self.brush_size // 2
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill='white', outline='white')
        self.draw.ellipse([x-r, y-r, x+r, y+r], fill='white')
        
        self.on_canvas_update()

    def paint(self, event):
        x, y = event.x, event.y
        r = self.brush_size // 2
        
        if self.last_x is not None and self.last_y is not None:
            # Draw line on canvas (interpolates automatically)
            self.canvas.create_line(self.last_x, self.last_y, x, y, 
                                    width=self.brush_size, fill='white', 
                                    capstyle=tk.ROUND, smooth=True)
            # Draw line on PIL image
            self.draw.line([self.last_x, self.last_y, x, y], 
                            fill='white', width=self.brush_size)
        
        # Draw circle at current position for smooth joins
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill='white', outline='white')
        self.draw.ellipse([x-r, y-r, x+r, y+r], fill='white')
        
        self.last_x = x
        self.last_y = y
        
        self.on_canvas_update()
        
    def on_release(self, event):
        self.last_x = None
        self.last_y = None

        if self.debug:
            preview = Image.fromarray((self.img_array.squeeze() * 255).astype(np.uint8), mode='L')
            preview.show()
            self.image.show()

    def on_canvas_update(self):
        # Downsample while preserving bright pixel intensity
        downsampled = self.downsample_preserve_brightness(self.image, target_size=(28, 28))
        self.img_array = LeNet1.preprocess(downsampled)
        out = self.net.inference(self.img_array)

        self.update_prediction_bar(out)

        click.echo("Network output activations:\n--")
        click.echo("\n".join(f"{i} : {float(activation):.6f}" for i, activation in enumerate(out)))
        predicted_class = np.argmax(out)
        click.echo(f"--\nPredicted class: {predicted_class}")
        
    def downsample_preserve_brightness(self, image, target_size=(28, 28)):
        """Downsample using max pooling to preserve bright pixels."""     
        # Convert to numpy array
        img_array = np.array(image, dtype=np.float32) / 255.0
        
        # Calculate pooling window size
        h_factor = image.height // target_size[1]
        w_factor = image.width // target_size[0]
        
        # Max pooling
        result = np.zeros(target_size[::-1], dtype=np.float32)  # (height, width)
        for i in range(target_size[1]):
            for j in range(target_size[0]):
                window = img_array[i*h_factor:(i+1)*h_factor, j*w_factor:(j+1)*w_factor]
                result[i, j] = np.max(window) if window.size > 0 else 0
        
        # Convert back to PIL Image
        return Image.fromarray((result * 255).astype(np.uint8), mode='L')

    def update_prediction_bar(self, out):
        """Update the brightness of digit labels based on output activations."""
        out = out * 127.5 + 127.5 # transform from range [-1,1] to [0,255]
        for i, activation in enumerate(out):
            activation = int(activation)
            bg_color = f'#{activation:02x}{activation:02x}{activation:02x}' # hex format
            self.digit_labels[i].config(bg=bg_color)

    def clear(self):
        self.canvas.delete('all')
        self.image = Image.new('L', (self.width, self.height), 'black')
        self.draw = ImageDraw.Draw(self.image)
        self.update_prediction_bar(-np.ones(10))
