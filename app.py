
from flask import Flask, render_template, redirect, url_for, request, flash, abort, send_from_directory
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from forms import RegisterForm, LoginForm
from models import db, User, Student

import os
import pandas as pd

# Initialize Flask app
app = Flask(__name__, instance_relative_config=True)

# Configuration
app.config['SECRET_KEY'] = 'my-secret-key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(app.instance_path, 'app.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024

# Initialize database and login manager
db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'


# Load user
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


def admin_required():
    if current_user.role != 'admin':
        abort(403)


# Home page
@app.route('/')
def home():
    return render_template('home.html')


# About page
@app.route('/about')
def about():
    return render_template('about.html')


# Contact page
@app.route('/contact')
def contact():
    return render_template('contact.html')


# Register new user
@app.route('/register', methods=['GET', 'POST'])
def register():
    form = RegisterForm()

    if form.validate_on_submit():
        print("Form submitted!")

        existing_user = User.query.filter_by(email=form.email.data).first()

        if existing_user:
            flash("Email already registered.")
            return redirect(url_for('register'))

        hashed_pw = generate_password_hash(
            form.password.data,
            method='pbkdf2:sha256'
        )

        user = User(email=form.email.data, password=hashed_pw)

        db.session.add(user)
        db.session.commit()

        flash("Registration successful!")
        return redirect(url_for('login'))

    return render_template('register.html', form=form)


# Login existing user
@app.route('/login', methods=['GET', 'POST'])
def login():
    form = LoginForm()

    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()

        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash("Logged in successfully.")
            return redirect(url_for('research_dashboard'))

        else:
            flash("Invalid email or password.")

    return render_template('login.html', form=form)


# Logout user
@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash("You have been logged out.")
    return redirect(url_for('home'))


# Profile management
@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        display_name = request.form.get('display_name')
        current_user.display_name = display_name

        file = request.files.get('profile_image')

        if file and file.filename:
            filename = secure_filename(file.filename)
            extension = filename.rsplit('.', 1)[-1].lower()

            if extension not in ['jpg', 'jpeg', 'png', 'gif']:
                flash("Invalid image format.")
                return redirect(url_for('profile'))

            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

            filename = f"user_{current_user.id}_{filename}"
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))

            current_user.profile_image = filename

        db.session.commit()
        flash("Profile updated successfully!")
        return redirect(url_for('profile'))

    return render_template('profile.html')


# Display all students
@app.route('/students')
@login_required
def students():
    student_list = Student.query.order_by(Student.full_name).all()
    return render_template('students.html', students=student_list)


# Add new student
@app.route('/add-student', methods=['POST'])
@login_required
def add_student():
    admin_required()

    name = request.form['name']
    email = request.form['email']

    student = Student(full_name=name, email=email)
    db.session.add(student)
    db.session.commit()

    return redirect(url_for('students'))


# Delete a student
@app.route('/delete-student/<int:id>')
@login_required
def delete_student(id):
    admin_required()

    student = Student.query.get_or_404(id)

    db.session.delete(student)
    db.session.commit()

    return redirect(url_for('students'))


# Research dashboard
@app.route('/research')
@login_required
def research_dashboard():

    processed_folder = os.path.join(
        app.root_path, 'data', 'processed'
    )

    csv_files = {
        'statistics': 'statistical_summary.csv',
        'group_comparison': 'group_comparison.csv',
        'correlation': 'correlation_results.csv',
        'outliers': 'outlier_summary.csv'
    }

    table_titles = {
        'statistics': 'Descriptive Statistics',
        'group_comparison': 'Inversion and Non-Inversion Comparison',
        'correlation': 'Correlation Analysis',
        'outliers': 'Outlier Assessment'
    }

    tables = {}

    for key, filename in csv_files.items():
        file_path = os.path.join(processed_folder, filename)

        if os.path.isfile(file_path):
            df = pd.read_csv(file_path)
            df = df.fillna('')

            tables[key] = {
                'title': table_titles[key],
                'columns': df.columns.tolist(),
                'rows': df.to_dict(orient='records')
            }
        else:
            tables[key] = {
                'title': table_titles[key],
                'columns': [],
                'rows': []
            }

    return render_template(
        'research/dashboard.html',
        tables=tables
    )


# Protected graph files
@app.route('/research/graphs/<filename>')
@login_required
def research_graph(filename):
    allowed = [
        'graph1_co_comparison.png',
        'graph2_location_comparison.png',
        'graph3_temperature_distribution.png'
    ]

    if filename not in allowed:
        abort(404)

    return send_from_directory(
        os.path.join(app.root_path, 'outputs', 'graphs'),
        filename
    )


# Protected animation files
@app.route('/research/animations/<filename>')
@login_required
def research_animation(filename):
    allowed = [
        'animation1_co_over_time.html',
        'animation2_inversion_distribution.html'
    ]

    if filename not in allowed:
        abort(404)

    return send_from_directory(
        os.path.join(app.root_path, 'outputs', 'animations'),
        filename
    )


# Error handler
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404


# Run application
if __name__ == '__main__':
    os.makedirs(app.instance_path, exist_ok=True)

    with app.app_context():
        db.create_all()

    app.run(debug=True, port=5001)
