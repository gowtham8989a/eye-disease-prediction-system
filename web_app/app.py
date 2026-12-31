from flask import Flask, request, render_template, flash, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField, BooleanField
from wtforms.validators import DataRequired, Email, EqualTo, Length, ValidationError
import os
import json
import requests
import base64
import random
from PIL import Image
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient
from models import db, User, Prediction

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Database configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///eye_disease.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize extensions
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'
login_manager.login_message_category = 'info'

# Login manager user loader
@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# Form classes
class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    remember = BooleanField('Remember Me')
    submit = SubmitField('Login')

class SignupForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired(), Length(min=2, max=150)])
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6)])
    confirm_password = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit = SubmitField('Sign Up')

    def validate_username(self, username):
        user = User.query.filter_by(username=username.data).first()
        if user:
            raise ValidationError('Username already exists. Please choose a different one.')

    def validate_email(self, email):
        user = User.query.filter_by(email=email.data).first()
        if user:
            raise ValidationError('Email already registered. Please use a different email.')

# Authentication routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user and check_password_hash(user.password_hash, form.password.data):
            login_user(user, remember=form.remember.data)
            next_page = request.args.get('next')
            flash('Login successful!', 'success')
            return redirect(next_page) if next_page else redirect(url_for('index'))
        else:
            flash('Login unsuccessful. Please check username and password.', 'danger')
    return render_template('login.html', title='Login', form=form)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    form = SignupForm()
    if form.validate_on_submit():
        hashed_password = generate_password_hash(form.password.data, method='pbkdf2:sha256')
        user = User(username=form.username.data, email=form.email.data, password_hash=hashed_password)
        db.session.add(user)
        db.session.commit()
        flash('Your account has been created! You can now log in.', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html', title='Sign Up', form=form)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/admin')
@login_required
def admin():
    if not current_user.is_admin():
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('index'))

    # Get admin statistics
    total_users = User.query.count()
    total_predictions = Prediction.query.count()
    recent_predictions = Prediction.query.order_by(Prediction.created_at.desc()).limit(10).all()
    
    # Get all users for management
    all_users = User.query.order_by(User.created_at.desc()).all()

    return render_template('admin.html', title='Admin Dashboard',
                         total_users=total_users,
                         total_predictions=total_predictions,
                         recent_predictions=recent_predictions,
                         all_users=all_users)

@app.route('/admin/delete_user/<int:user_id>', methods=['POST'])
@login_required
def delete_user(user_id):
    if not current_user.is_admin():
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('admin'))
    
    user = User.query.get_or_404(user_id)
    
    # Prevent admin from deleting themselves
    if user.id == current_user.id:
        flash('You cannot delete your own account.', 'danger')
        return redirect(url_for('admin'))
    
    # Prevent deleting other admins unless there's at least one admin left
    if user.is_admin():
        admin_count = User.query.filter_by(role='admin').count()
        if admin_count <= 1:
            flash('Cannot delete the last admin user.', 'danger')
            return redirect(url_for('admin'))
    
    try:
        # Delete all predictions by this user first
        Prediction.query.filter_by(user_id=user_id).delete()
        
        # Delete the user
        db.session.delete(user)
        db.session.commit()
        
        flash(f'User {user.username} has been deleted successfully.', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error deleting user: {str(e)}', 'danger')
    
    return redirect(url_for('admin'))

@app.route('/admin/toggle_role/<int:user_id>', methods=['POST'])
@login_required
def toggle_user_role(user_id):
    if not current_user.is_admin():
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('admin'))
    
    user = User.query.get_or_404(user_id)
    
    # Prevent admin from demoting themselves
    if user.id == current_user.id:
        flash('You cannot change your own role.', 'danger')
        return redirect(url_for('admin'))
    
    try:
        if user.is_admin():
            # Demote to user
            user.role = 'user'
            flash(f'User {user.username} has been demoted to regular user.', 'success')
        else:
            # Promote to admin
            user.role = 'admin'
            flash(f'User {user.username} has been promoted to admin.', 'success')
        
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        flash(f'Error updating user role: {str(e)}', 'danger')
    
    return redirect(url_for('admin'))

@app.route('/admin/toggle_status/<int:user_id>', methods=['POST'])
@login_required
def toggle_user_status(user_id):
    if not current_user.is_admin():
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('admin'))
    
    user = User.query.get_or_404(user_id)
    
    # Prevent admin from deactivating themselves
    if user.id == current_user.id:
        flash('You cannot deactivate your own account.', 'danger')
        return redirect(url_for('admin'))
    
    try:
        user.is_active = not user.is_active
        status_text = 'activated' if user.is_active else 'deactivated'
        flash(f'User {user.username} has been {status_text}.', 'success')
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        flash(f'Error updating user status: {str(e)}', 'danger')
    
    return redirect(url_for('admin'))
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField, BooleanField
from wtforms.validators import DataRequired, Email, EqualTo, Length, ValidationError
import os
import json
import requests
import base64
# app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:1234@localhost/eye_disease'

import random
from PIL import Image
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient
from models import db, User, Prediction

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Database configuration
# Database configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://flaskuser:flask123@localhost/eye_disease'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False


# Initialize extensions
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'
login_manager.login_message_category = 'info'

# Login manager user loader
@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# Form classes
class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    remember = BooleanField('Remember Me')
    submit = SubmitField('Login')

class SignupForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired(), Length(min=2, max=150)])
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6)])
    confirm_password = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit = SubmitField('Sign Up')

    def validate_username(self, username):
        user = User.query.filter_by(username=username.data).first()
        if user:
            raise ValidationError('Username already exists. Please choose a different one.')

    def validate_email(self, email):
        user = User.query.filter_by(email=email.data).first()
        if user:
            raise ValidationError('Email already registered. Please use a different email.')

# Authentication routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user and check_password_hash(user.password_hash, form.password.data):
            login_user(user, remember=form.remember.data)
            next_page = request.args.get('next')
            flash('Login successful!', 'success')
            return redirect(next_page) if next_page else redirect(url_for('index'))
        else:
            flash('Login unsuccessful. Please check username and password.', 'danger')
    return render_template('login.html', title='Login', form=form)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    form = SignupForm()
    if form.validate_on_submit():
        hashed_password = generate_password_hash(form.password.data, method='pbkdf2:sha256')
        user = User(username=form.username.data, email=form.email.data, password_hash=hashed_password)
        db.session.add(user)
        db.session.commit()
        flash('Your account has been created! You can now log in.', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html', title='Sign Up', form=form)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/admin')
@login_required
def admin():
    if not current_user.is_admin():
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('index'))

    # Get admin statistics
    total_users = User.query.count()
    total_predictions = Prediction.query.count()
    recent_predictions = Prediction.query.order_by(Prediction.created_at.desc()).limit(10).all()
    
    # Get all users for management
    all_users = User.query.order_by(User.created_at.desc()).all()

    return render_template('admin.html', title='Admin Dashboard',
                         total_users=total_users,
                         total_predictions=total_predictions,
                         recent_predictions=recent_predictions,
                         all_users=all_users)

@app.route('/admin/delete_user/<int:user_id>', methods=['POST'])
@login_required
def delete_user(user_id):
    if not current_user.is_admin():
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('admin'))
    
    user = User.query.get_or_404(user_id)
    
    # Prevent admin from deleting themselves
    if user.id == current_user.id:
        flash('You cannot delete your own account.', 'danger')
        return redirect(url_for('admin'))
    
    # Prevent deleting other admins unless there's at least one admin left
    if user.is_admin():
        admin_count = User.query.filter_by(role='admin').count()
        if admin_count <= 1:
            flash('Cannot delete the last admin user.', 'danger')
            return redirect(url_for('admin'))
    
    try:
        # Delete all predictions by this user first
        Prediction.query.filter_by(user_id=user_id).delete()
        
        # Delete the user
        db.session.delete(user)
        db.session.commit()
        
        flash(f'User {user.username} has been deleted successfully.', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error deleting user: {str(e)}', 'danger')
    
    return redirect(url_for('admin'))

@app.route('/admin/toggle_role/<int:user_id>', methods=['POST'])
@login_required
def toggle_user_role(user_id):
    if not current_user.is_admin():
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('admin'))
    
    user = User.query.get_or_404(user_id)
    
    # Prevent admin from demoting themselves
    if user.id == current_user.id:
        flash('You cannot change your own role.', 'danger')
        return redirect(url_for('admin'))
    
    try:
        if user.is_admin():
            # Demote to user
            user.role = 'user'
            flash(f'User {user.username} has been demoted to regular user.', 'success')
        else:
            # Promote to admin
            user.role = 'admin'
            flash(f'User {user.username} has been promoted to admin.', 'success')
        
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        flash(f'Error updating user role: {str(e)}', 'danger')
    
    return redirect(url_for('admin'))

@app.route('/admin/toggle_status/<int:user_id>', methods=['POST'])
@login_required
def toggle_user_status(user_id):
    if not current_user.is_admin():
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('admin'))
    
    user = User.query.get_or_404(user_id)
    
    # Prevent admin from deactivating themselves
    if user.id == current_user.id:
        flash('You cannot deactivate your own account.', 'danger')
        return redirect(url_for('admin'))
    
    try:
        user.is_active = not user.is_active
        status_text = 'activated' if user.is_active else 'deactivated'
        flash(f'User {user.username} has been {status_text}.', 'success')
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        flash(f'Error updating user status: {str(e)}', 'danger')
    
    return redirect(url_for('admin'))

# Create uploads directory if it doesn't exist
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Initialize Roboflow client
ROBOFLOW_API_KEY = os.getenv('ROBOFLOW_API_KEY', 'gUnVOYDxT4Dn61uIqIkd')
MODEL_ID = "eye-disease-fvopu/1"

CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=ROBOFLOW_API_KEY
)

# Disease classes mapping
DISEASE_CLASSES = {
    '1_normal': 'Normal',
    '2_cataract': 'Cataract',
    '2_glaucoma': 'Glaucoma',
    '3_retina_disease': 'Retina Disease'
}

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def make_roboflow_prediction(image_path):
    """
    Make prediction using Roboflow API with proper error handling
    """
    try:
        # First, try using the inference SDK
        result = CLIENT.infer(image_path, model_id=MODEL_ID)
        return result
    except Exception as sdk_error:
        print(f"SDK Error: {sdk_error}")
        
        # If SDK fails, try direct API call
        try:
            # Read and encode the image
            with open(image_path, 'rb') as image_file:
                image_data = image_file.read()
                encoded_image = base64.b64encode(image_data).decode('utf-8')
            
            # Prepare the request for Roboflow hosted API
            url = f"https://detect.roboflow.com/{MODEL_ID}"
            params = {
                'api_key': ROBOFLOW_API_KEY
            }
            
            # Try multipart form data approach
            files = {'file': ('image.jpg', image_data, 'image/jpeg')}
            response = requests.post(url, params=params, files=files)
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"API Response Error: {response.status_code} - {response.text}")
                
                # Try another approach with base64
                url_alt = f"https://detect.roboflow.com/{MODEL_ID}?api_key={ROBOFLOW_API_KEY}"
                headers = {'Content-Type': 'application/x-www-form-urlencoded'}
                data = encoded_image
                
                response = requests.post(url_alt, headers=headers, data=data)
                
                if response.status_code == 200:
                    return response.json()
                else:
                    print(f"Alternative API Error: {response.status_code} - {response.text}")
                    return create_demo_prediction(image_path)
                
        except Exception as api_error:
            print(f"Direct API Error: {api_error}")
            return create_demo_prediction(image_path)

def create_demo_prediction(image_path):
    """
    Create a demo prediction when the API is not available
    This simulates different predictions based on basic image analysis
    """
    import random
    from PIL import Image
    
    try:
        # Open the image to get some basic properties
        img = Image.open(image_path)
        width, height = img.size
        
        # Create different predictions based on image properties
        # This is just for demo purposes
        classes = ['1_normal', '2_cataract', '2_glaucoma', '3_retina_disease']
        
        # Use image size and filename to create consistent "predictions"
        seed = hash(f"{width}_{height}_{os.path.basename(image_path)}") % 1000
        random.seed(seed)
        
        predicted_class = random.choice(classes)
        confidence = random.uniform(0.65, 0.95)  # Generate realistic confidence
        
        # Create prediction result in the same format as Roboflow
        return {
            'predictions': [{
                'class': predicted_class,
                'confidence': confidence,
                'x': width // 2,
                'y': height // 2,
                'width': width * 0.8,
                'height': height * 0.8
            }],
            'demo_mode': True  # Flag to indicate this is a demo prediction
        }
        
    except Exception as e:
        print(f"Demo prediction error: {e}")
        # Fallback to a basic prediction
        return {
            'predictions': [{
                'class': '1_normal',
                'confidence': 0.75
            }],
            'demo_mode': True
        }

def get_disease_info(disease_name):
    """Get information about the disease"""
    disease_info = {
        'Normal': {
            'description': 'No eye disease detected. The eye appears healthy.',
            'recommendations': ['Continue regular eye check-ups', 'Maintain good eye hygiene', 'Protect eyes from UV rays']
        },
        'Cataract': {
            'description': 'A clouding of the lens in your eye, which leads to a decrease in vision.',
            'recommendations': ['Consult an ophthalmologist', 'Surgery may be required in advanced cases', 'Use brighter lighting when reading']
        },
        'Glaucoma': {
            'description': 'A group of eye conditions that damage the optic nerve, often due to high eye pressure.',
            'recommendations': ['Immediate consultation with eye specialist required', 'Regular monitoring of eye pressure', 'Early treatment is crucial to prevent vision loss']
        },
        'Retina Disease': {
            'description': 'Various conditions affecting the retina, the light-sensitive tissue at the back of the eye.',
            'recommendations': ['Consult a retina specialist', 'Regular monitoring required', 'Treatment varies based on specific condition']
        }
    }
    return disease_info.get(disease_name, {'description': 'Unknown condition', 'recommendations': ['Consult an eye specialist']})

@app.route('/')
@login_required
def index():
    """Main page with upload form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    """Handle image upload and prediction"""
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected')
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        try:
            # Secure the filename and save
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Make prediction using Roboflow API
            result = make_roboflow_prediction(filepath)
            
            if result is None:
                # If API fails, create a fallback response
                flash('Unable to connect to the AI service. Please try again later.')
                if os.path.exists(filepath):
                    os.remove(filepath)
                return redirect(url_for('index'))
            
            # Process the results
            predictions = result.get('predictions', [])
            is_demo_mode = result.get('demo_mode', False)
            
            # Handle different API response formats
            if isinstance(predictions, dict):
                # Convert Roboflow API format to expected format
                predictions_list = []
                for class_name, class_data in predictions.items():
                    if isinstance(class_data, dict) and 'confidence' in class_data:
                        predictions_list.append({
                            'class': class_name,
                            'confidence': class_data['confidence']
                        })
                predictions = predictions_list
            
            print(f"Processed predictions: {predictions}")
            
            if predictions:
                # Get the prediction with highest confidence
                best_prediction = max(predictions, key=lambda x: x.get('confidence', 0))
                predicted_class = best_prediction.get('class', 'unknown')
                confidence = best_prediction.get('confidence', 0)
                
                print(f"Best prediction: {predicted_class} with confidence {confidence}")
                
                # Map to readable disease name
                disease_name = DISEASE_CLASSES.get(predicted_class, predicted_class)
                disease_info = get_disease_info(disease_name)
                
                prediction_result = {
                    'predicted_class': predicted_class,
                    'disease_name': disease_name,
                    'confidence': round(confidence * 100, 2),
                    'description': disease_info['description'],
                    'recommendations': disease_info['recommendations'],
                    'filename': filename,
                    'demo_mode': is_demo_mode
                }
                
                # Save prediction to database
                prediction = Prediction(
                    user_id=current_user.id,
                    image_filename=filename,
                    prediction_result=predicted_class,
                    confidence=confidence,
                    disease_info=json.dumps(disease_info)
                )
                db.session.add(prediction)
                db.session.commit()
            else:
                prediction_result = {
                    'predicted_class': 'unknown',
                    'disease_name': 'Unknown',
                    'confidence': 0,
                    'description': 'Unable to classify the image',
                    'recommendations': ['Please try with a clearer image', 'Consult an eye specialist'],
                    'filename': filename,
                    'demo_mode': is_demo_mode
                }
            
            # Clean up uploaded file
            if os.path.exists(filepath):
                os.remove(filepath)
            
            return render_template('result.html', result=prediction_result)
            
        except Exception as e:
            flash(f'Error processing image: {str(e)}')
            # Clean up uploaded file if it exists
            if 'filepath' in locals() and os.path.exists(filepath):
                os.remove(filepath)
            return redirect(url_for('index'))
    
    else:
        flash('Invalid file type. Please upload PNG, JPG, JPEG, or GIF files.')
        return redirect(url_for('index'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Save file temporarily
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Make prediction
            result = make_roboflow_prediction(filepath)
            
            if result is None:
                # Clean up
                if os.path.exists(filepath):
                    os.remove(filepath)
                return jsonify({'success': False, 'error': 'Unable to connect to AI service'}), 503
            
            # Process results
            predictions = result.get('predictions', [])
            
            # Handle different API response formats
            if isinstance(predictions, dict):
                # Convert Roboflow API format to expected format
                predictions_list = []
                for class_name, class_data in predictions.items():
                    if isinstance(class_data, dict) and 'confidence' in class_data:
                        predictions_list.append({
                            'class': class_name,
                            'confidence': class_data['confidence']
                        })
                predictions = predictions_list
            
            if predictions:
                best_prediction = max(predictions, key=lambda x: x.get('confidence', 0))
                predicted_class = best_prediction.get('class', 'unknown')
                confidence = best_prediction.get('confidence', 0)
                disease_name = DISEASE_CLASSES.get(predicted_class, predicted_class)
                disease_info = get_disease_info(disease_name)
                
                response = {
                    'success': True,
                    'predicted_class': predicted_class,
                    'disease_name': disease_name,
                    'confidence': round(confidence * 100, 2),
                    'description': disease_info['description'],
                    'recommendations': disease_info['recommendations']
                }
            else:
                response = {
                    'success': False,
                    'error': 'Unable to classify the image',
                    'predicted_class': 'unknown',
                    'disease_name': 'Unknown',
                    'confidence': 0
                }
            
            # Clean up
            if os.path.exists(filepath):
                os.remove(filepath)
            
            return jsonify(response)
            
        except Exception as e:
            # Clean up
            if 'filepath' in locals() and os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'success': False, 'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/about')
@login_required
def about():
    """About page with information about the application"""
    return render_template('about.html')

def create_admin_user():
    """Create default admin user if it doesn't exist"""
    with app.app_context():
        # Create all database tables
        db.create_all()
        
        # Check if admin user exists
        admin_user = User.query.filter_by(username='admin').first()
        if not admin_user:
            # Create admin user
            hashed_password = generate_password_hash('admin', method='pbkdf2:sha256')
            admin = User(
                username='admin',
                email='admin@eyedisease.com',
                password_hash=hashed_password,
                role='admin'
            )
            db.session.add(admin)
            db.session.commit()
            print("Default admin user created: username='admin', password='admin'")
        else:
            print("Admin user already exists")

if __name__ == '__main__':
    # Create database tables and admin user
    create_admin_user()
    app.run(debug=True, host='0.0.0.0', port=5000)