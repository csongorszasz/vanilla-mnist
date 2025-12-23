from PIL import Image, ImageDraw, ImageTk
from io import BytesIO
import tkinter as tk
from vanillamnist.nn.lenet1 import LeNet1
import click
from vanillamnist import BEST_MODEL_PATH, NetworkStateManager, State
import numpy as np

class Canvas:
    def __init__(self, root, width=588, height=588, brush_radius=1, model_path=None, debug=False):
        self.root = root
        self.display_width = width
        self.display_height = height
        self.pixel_size = width // 28  # Scale factor for 28x28 grid
        self.brush_radius = brush_radius  # Number of pixels from center (1 = 3x3 brush, 2 = 5x5, etc.)

        # Track last position for interpolation
        self.last_x = None
        self.last_y = None
        
        # Track cursor preview rectangles
        self.preview_rects = []

        # Create frame for canvas and preview
        canvas_frame = tk.Frame(root, bg='black')
        canvas_frame.pack()

        # Create left side frame for prediction bar and canvas
        left_frame = tk.Frame(canvas_frame, bg='black')
        left_frame.pack(side=tk.LEFT)

        # Create prediction bar at the top (same width as canvas)
        self.prediction_frame = tk.Frame(left_frame, bg='black', height=60, width=width)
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
        self.canvas = tk.Canvas(left_frame, width=width, height=height, bg='black', highlightthickness=1, highlightbackground='#404040')
        self.canvas.pack()

        # Create preview canvas on the right
        preview_size = 140
        preview_frame = tk.Frame(canvas_frame, bg='black')
        preview_frame.pack(side=tk.LEFT, padx=20)
        
        tk.Label(preview_frame, text='Preprocessed', font=('Arial', 10), bg='black', fg='white').pack()
        self.preview_canvas = tk.Canvas(preview_frame, width=preview_size, height=preview_size, bg='black', highlightthickness=1, highlightbackground='#404040')
        self.preview_canvas.pack()
        
        # Create 28x28 PIL Image for drawing
        self.image = Image.new('L', (28, 28), 'black')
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
        self.canvas.bind('<Motion>', self.show_cursor_preview)
        self.canvas.bind('<Leave>', self.hide_cursor_preview)
        
        # Add button
        button_frame = tk.Frame(left_frame)
        button_frame.pack(fill=tk.X)
        clear_button = tk.Button(
            button_frame, 
            text='Clear', 
            command=self.clear, 
            bg='#0f0f0f', 
            fg='white', 
            borderwidth=0, 
            highlightthickness=0,
            activebackground='#333333',
            activeforeground='white'
        )
        clear_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        # Bind hover events
        clear_button.bind('<Enter>', lambda e: clear_button.config(bg='#1a1a1a'))
        clear_button.bind('<Leave>', lambda e: clear_button.config(bg='#0f0f0f'))

        self.net = LeNet1.from_pickle(model_path=model_path or BEST_MODEL_PATH)
        self.debug = debug

    def canvas_to_grid(self, x, y):
        """Convert canvas coordinates to 28x28 grid coordinates."""
        grid_x = x // self.pixel_size
        grid_y = y // self.pixel_size
        return max(0, min(27, grid_x)), max(0, min(27, grid_y))

    def show_cursor_preview(self, event):
        """Show gray preview of brush under cursor."""
        # Clear old preview
        for rect in self.preview_rects:
            self.canvas.delete(rect)
        self.preview_rects.clear()
        
        grid_x, grid_y = self.canvas_to_grid(event.x, event.y)
        
        # Draw preview squares
        for dx in range(-self.brush_radius, self.brush_radius + 1):
            for dy in range(-self.brush_radius, self.brush_radius + 1):
                px = grid_x + dx
                py = grid_y + dy
                # Check bounds
                if 0 <= px < 28 and 0 <= py < 28:
                    x0 = px * self.pixel_size
                    y0 = py * self.pixel_size
                    x1 = x0 + self.pixel_size
                    y1 = y0 + self.pixel_size
                    rect = self.canvas.create_rectangle(
                        x0, y0, x1, y1, 
                        fill='#808080', 
                        outline='',
                        stipple='gray50',
                        tags='preview'
                    )
                    self.preview_rects.append(rect)

    def hide_cursor_preview(self, event):
        """Hide cursor preview when mouse leaves canvas."""
        for rect in self.preview_rects:
            self.canvas.delete(rect)
        self.preview_rects.clear()

    def start_paint(self, event):
        # Remove instruction text on first draw
        if self.instruction_text:
            self.canvas.delete(self.instruction_text)
            self.instruction_text = None

        # Hide preview when drawing
        self.hide_cursor_preview(event)

        grid_x, grid_y = self.canvas_to_grid(event.x, event.y)
        self.last_x = grid_x
        self.last_y = grid_y
        
        self.draw_pixel(grid_x, grid_y)
        self.on_canvas_update()

    def draw_pixel(self, grid_x, grid_y):
        """Draw a pixel on both the PIL image and canvas."""
        for dx in range(-self.brush_radius, self.brush_radius + 1):
            for dy in range(-self.brush_radius, self.brush_radius + 1):
                px = grid_x + dx
                py = grid_y + dy
                # Check bounds
                if 0 <= px < 28 and 0 <= py < 28:
                    self.draw.point((px, py), fill='white')
                    
                    # Draw scaled pixel on canvas
                    x0 = px * self.pixel_size
                    y0 = py * self.pixel_size
                    x1 = x0 + self.pixel_size
                    y1 = y0 + self.pixel_size
                    self.canvas.create_rectangle(x0, y0, x1, y1, fill='white', outline='white')

    def start_paint(self, event):
        # Remove instruction text on first draw
        if self.instruction_text:
            self.canvas.delete(self.instruction_text)
            self.instruction_text = None

        grid_x, grid_y = self.canvas_to_grid(event.x, event.y)
        self.last_x = grid_x
        self.last_y = grid_y
        
        self.draw_pixel(grid_x, grid_y)
        self.on_canvas_update()

    def paint(self, event):
        grid_x, grid_y = self.canvas_to_grid(event.x, event.y)
        
        if self.last_x is not None and self.last_y is not None:
            # Interpolate between last and current position
            dx = abs(grid_x - self.last_x)
            dy = abs(grid_y - self.last_y)
            steps = max(dx, dy)
            
            if steps > 0:
                for i in range(steps + 1):
                    t = i / steps
                    interp_x = int(self.last_x + t * (grid_x - self.last_x))
                    interp_y = int(self.last_y + t * (grid_y - self.last_y))
                    self.draw_pixel(interp_x, interp_y)
        
        self.draw_pixel(grid_x, grid_y)
        
        self.last_x = grid_x
        self.last_y = grid_y
        
        self.on_canvas_update()
        
    def on_release(self, event):
        self.last_x = None
        self.last_y = None

        if self.debug:
            preview = Image.fromarray((self.img_array.squeeze() * 255).astype(np.uint8), mode='L')
            preview.show()
            self.image.show()

    def on_canvas_update(self):
        self.img_array = LeNet1.preprocess(self.image)
        out = self.net.inference(self.img_array)

        self.update_prediction_bar(out)
        self.update_preview()

        click.echo("Network output activations:\n--")
        click.echo("\n".join(f"{i} : {float(activation):.6f}" for i, activation in enumerate(out)))
        predicted_class = np.argmax(out)
        click.echo(f"--\nPredicted class: {predicted_class}")

    def update_preview(self):
        """Update the preview canvas with the preprocessed image."""
        # Convert preprocessed array back to displayable image
        # img_array is in range [-1, 1], convert to [0, 255]
        preview_data = ((self.img_array.squeeze() + 1) * 127.5).astype(np.uint8)
        preview_img = Image.fromarray(preview_data, mode='L')
        
        # Scale up to preview canvas size
        preview_size = 140
        preview_img = preview_img.resize((preview_size, preview_size), Image.NEAREST)
        
        # Convert to PhotoImage and display
        self.preview_photo = ImageTk.PhotoImage(preview_img)
        self.preview_canvas.delete('all')
        self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self.preview_photo)

    def update_prediction_bar(self, out):
        """Update the brightness of digit labels based on output activations."""
        out = out * 127.5 + 127.5 # transform from range [-1,1] to [0,255]
        for i, activation in enumerate(out):
            activation = int(activation)
            bg_color = f'#{activation:02x}{activation:02x}{activation:02x}' # hex format
            self.digit_labels[i].config(bg=bg_color)

    def clear(self):
        self.canvas.delete('all')
        self.image = Image.new('L', (28, 28), 'black')
        self.draw = ImageDraw.Draw(self.image)
        self.update_prediction_bar(-np.ones(10))
        self.preview_canvas.delete('all')