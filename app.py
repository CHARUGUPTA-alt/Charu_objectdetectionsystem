import cv2
import os
import uuid
import time
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SESSION_REFRESH_EACH_REQUEST'] = True
db = SQLAlchemy(app)  

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message_category = "danger"

model = YOLO("yolov8n.pt")
os.makedirs("static", exist_ok=True)

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'mp4', 'avi', 'mov'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    email = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))

    def __init__(self, name, email, password):
        self.name = name
        self.email = email
        self.password = generate_password_hash(password)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

@app.route('/')
@login_required
def home():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
        if user:
            flash("User already exists!")
            return redirect('/register')

        new_user = User(name=name, email=email, password=password)
        db.session.add(new_user)
        db.session.commit()
        return redirect('/login')

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))

    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()

        if not user:
            flash("User not found! Please register first.", "danger")
            return redirect(url_for('login'))

        if not check_password_hash(user.password, password):
            flash("Invalid password. Please try again.", "danger")
            return redirect(url_for('login'))
            
        login_user(user)
        return redirect(url_for('home'))

    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/detect', methods=['POST'])
@login_required
def detect_objects():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded', 'status': 'failed'}), 400
        
        file = request.files['image']
        if not allowed_file(file.filename):
            return jsonify({'error': 'Only JPG, JPEG, PNG allowed!', 'status': 'failed'}), 400

        ext = file.filename.rsplit('.', 1)[1].lower()
        image_id = uuid.uuid4().hex  

        image_path = f"static/input_{image_id}.{ext}"
        output_path = f"static/output_{image_id}.{ext}"
        file.save(image_path)

        results = model(image_path)
        people_count = 0
        car_count = 0
        other_count = 0
        detected_objects = []

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                label_name = result.names[cls]
                conf = float(box.conf[0]) * 100
                detected_objects.append(f"{label_name} ({conf:.2f}%)")

                if label_name == "person":
                    people_count += 1
                elif label_name == "car":
                    car_count += 1
                else:
                    other_count += 1

        img = cv2.imread(image_path)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                label = f"{result.names[cls]}: {box.conf[0]:.2f}"
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imwrite(output_path, img)
        alert = people_count > 4

        return jsonify({
            'status': 'success',
            'image': os.path.basename(output_path),
            'objects': ', '.join(detected_objects),
            'people': people_count,
            'cars': car_count,
            'others': other_count,
            'alert': alert
        })

    except Exception as e:
        return jsonify({'error': str(e), 'status': 'failed'}), 500

@app.route('/detect_video', methods=['POST'])
@login_required
def detect_video():
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video uploaded'}), 400

        file = request.files['video']
        ext = file.filename.rsplit('.', 1)[1].lower()
        video_id = uuid.uuid4().hex

        input_video = f"static/input_{video_id}.{ext}"
        output_video = f"static/output_{video_id}.mp4"
        file.save(input_video)

        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            return jsonify({"error": "Video could not be opened"}), 400

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0 or fps > 100:
            fps = 25

        # Wapas 'mp4v' kar diya hai taaki direct download start ho sake bina library crash hue
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        if not out.isOpened():
            return jsonify({"error": "VideoWriter failed"}), 500

        total_people = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            people_in_frame = 0

            for result in results:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    label = result.names[cls]

                    if label == "person":
                        people_in_frame += 1

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            total_people = max(total_people, people_in_frame)
            out.write(frame)

        cap.release()
        out.release()
        
        time.sleep(1) # File complete flush delay

        if not os.path.exists(output_video) or os.path.getsize(output_video) < 1000:
            return jsonify({"error": "Video generation failed"}), 500

        return jsonify({
            "status": "success",
            "video": os.path.basename(output_video),
            "people": total_people
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)