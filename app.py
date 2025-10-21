import os
from flask import Flask, render_template, request, send_file
from werkzeug.utils import secure_filename
import torch
from PIL import Image
import numpy as np
from model import Generator
import torchvision.transforms as transforms

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['OUTPUT_FOLDER'] = 'static/outputs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Load the Generator model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Generator()
model.load_state_dict(torch.load('checkpoint1_gen', map_location=device))
model.to(device)
model.eval()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg'}

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/enhance')
def enhance():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return 'No file part', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        
        # Save the uploaded file
        file.save(input_path)
        
        # Process the image - UPDATED to match test procedure
        with torch.no_grad():
            # Use the same transforms as in your test code
            transform_low = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
            ])
            
            img = Image.open(input_path).convert('RGB')
            img = transform_low(img).unsqueeze(0).to(device)
            
            # Generate super-resolution image
            sr_img = model(img)
            sr_img = sr_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
            sr_img = (sr_img * 255).astype(np.uint8)
            
            # Save the result
            Image.fromarray(sr_img).save(output_path)
        
        return {'output_path': f'/static/outputs/{filename}'}
    
    return 'Invalid file type', 400

if __name__ == '__main__':
    app.run(debug=True) 