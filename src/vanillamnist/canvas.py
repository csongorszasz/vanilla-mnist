from PIL import Image, ImageDraw
from io import BytesIO
import tkinter as tk
from vanillamnist.nn.lenet1 import LeNet1
import click
from vanillamnist import BEST_MODEL_PATH, NetworkStateManager, State
import numpy as np

class Canvas:
    def __init__(self, root, width=450, height=450, brush_size=45, model_path=None):
        self.root = root
        self.width = width
        self.height = height
        self.brush_size = brush_size
        
        # Track last position for interpolation
        self.last_x = None
        self.last_y = None
        
        # Create canvas
        self.canvas = tk.Canvas(root, width=width, height=height, bg='black')
        self.canvas.pack()
        
        # Create PIL Image for drawing
        self.image = Image.new('L', (width, height), 'black')
        self.draw = ImageDraw.Draw(self.image)
        
        # Bind mouse events
        self.canvas.bind('<ButtonPress-1>', self.start_paint)
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<ButtonRelease-1>', self.on_release)
        
        # Add buttons
        button_frame = tk.Frame(root)
        button_frame.pack(fill=tk.X)
        tk.Button(button_frame, text='Clear', command=self.clear).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(button_frame, text='Quit', command=root.quit).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.net = LeNet1(model_path=model_path or BEST_MODEL_PATH)

    def start_paint(self, event):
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

        preview = Image.fromarray((self.img_array.squeeze() * 255).astype(np.uint8), mode='L')
        preview.show()
        self.image.show()

    def on_canvas_update(self):
        self.img_array = LeNet1.preprocess(self.image)
        out = self.net.inference(self.img_array)

        click.echo("Network output activations:\n--")
        click.echo("\n".join(f"{i} : {float(activation):.6f}" for i, activation in enumerate(out)))
        predicted_class = np.argmax(out)
        click.echo(f"--\nPredicted class: {predicted_class}")
        
    def clear(self):
        self.canvas.delete('all')
        self.image = Image.new('L', (self.width, self.height), 'black')
        self.draw = ImageDraw.Draw(self.image)
