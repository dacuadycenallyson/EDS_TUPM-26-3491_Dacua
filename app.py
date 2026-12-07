
from flask import (
    Flask,
    render_template,
    redirect,
    url_for,
    request,
    flash,
    abort,
    send_from_directory
)

from flask_wtf.csrf import CSRFProtect

from flask_login import (
    LoginManager,
    login_user,
    login_required,
    logout_user,
    current_user
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from forms import RegisterForm, LoginForm
from models import db, User, Student

import os
import sys
import subprocess
import pandas as pd


# --------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# INITIALIZE FLASK APPLICATION
# --------------------------------------------------

app = Flask(__name__, instance_relative_config=True)


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app.config['SECRET_KEY'] = os.getenv('SECRET_KEY')

if not app.config['SECRET_KEY']:
    raise RuntimeError(
        "SECRET_KEY is missing. Please configure it in the .env file."
    )

app.config['SQLALCHEMY_DATABASE_URI'] = (
    'sqlite:///' + os.path.join(app.instance_path, 'app.db')
)

app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

app.config['UPLOAD_FOLDER'] = os.path.join(
    app.root_path,
    'static',
    'uploads'
)

app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024


# --------------------------------------------------
# INITIALIZE EXTENSIONS
# --------------------------------------------------

csrf = CSRFProtect(app)

db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'


# --------------------------------------------------
# USER AUTHENTICATION
# --------------------------------------------------

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def admin_required():

    if not current_user.is_authenticated:
        abort(401)

    if current_user.role != 'admin':
        abort(403)


# --------------------------------------------------
# HOME AND INFORMATION PAGES
# --------------------------------------------------

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


# --------------------------------------------------
# USER REGISTRATION
# --------------------------------------------------

@app.route('/register', methods=['GET', 'POST'])
def register():

    form = RegisterForm()

    if form.validate_on_submit():

        existing_user = User.query.filter_by(
            email=form.email.data
        ).first()

        if existing_user:
            flash("Email already registered.")
            return redirect(url_for('register'))

        hashed_pw = generate_password_hash(
            form.password.data,
            method='pbkdf2:sha256'
        )

        user = User(
            email=form.email.data,
            password=hashed_pw
        )

        db.session.add(user)
        db.session.commit()

        flash("Registration successful!")

        return redirect(url_for('login'))

    return render_template(
        'register.html',
        form=form
    )


# --------------------------------------------------
# USER LOGIN
# --------------------------------------------------

@app.route('/login', methods=['GET', 'POST'])
def login():

    form = LoginForm()

    if form.validate_on_submit():

        user = User.query.filter_by(
            email=form.email.data
        ).first()

        if user and check_password_hash(
            user.password,
            form.password.data
        ):

            login_user(user)

            flash("Logged in successfully.")

            return redirect(
                url_for('research_dashboard')
            )

        flash("Invalid email or password.")

    return render_template(
        'login.html',
        form=form
    )


# --------------------------------------------------
# USER LOGOUT
# --------------------------------------------------

@app.route('/logout', methods=['POST'])
@login_required
def logout():

    logout_user()

    return render_template('logout.html')


# --------------------------------------------------
# PROFILE MANAGEMENT
# --------------------------------------------------

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():

    if request.method == 'POST':

        display_name = request.form.get('display_name')

        current_user.display_name = display_name

        file = request.files.get('profile_image')

        if file and file.filename:

            filename = secure_filename(file.filename)

            if '.' not in filename:
                flash("Invalid image format.")
                return redirect(url_for('profile'))

            extension = filename.rsplit('.', 1)[-1].lower()

            if extension not in ['jpg', 'jpeg', 'png', 'gif']:
                flash("Invalid image format.")
                return redirect(url_for('profile'))

            os.makedirs(
                app.config['UPLOAD_FOLDER'],
                exist_ok=True
            )

            filename = f"user_{current_user.id}_{filename}"

            file.save(
                os.path.join(
                    app.config['UPLOAD_FOLDER'],
                    filename
                )
            )

            current_user.profile_image = filename

        db.session.commit()

        flash("Profile updated successfully!")

        return redirect(url_for('profile'))

    return render_template('profile.html')


# --------------------------------------------------
# STUDENT MANAGEMENT
# --------------------------------------------------

@app.route('/students')
@login_required
def students():

    student_list = Student.query.order_by(
        Student.full_name
    ).all()

    return render_template(
        'students.html',
        students=student_list
    )


@app.route('/add-student', methods=['POST'])
@login_required
def add_student():

    admin_required()

    name = request.form['name']
    email = request.form['email']

    student = Student(
        full_name=name,
        email=email
    )

    db.session.add(student)
    db.session.commit()

    return redirect(url_for('students'))


@app.route('/delete-student/<int:id>', methods=['POST'])
@login_required
def delete_student(id):

    admin_required()

    student = Student.query.get_or_404(id)

    db.session.delete(student)
    db.session.commit()

    return redirect(url_for('students'))


# --------------------------------------------------
# RESEARCH DASHBOARD
# --------------------------------------------------


@app.route('/research')
@login_required
def research_dashboard():

    processed_folder = os.path.join(
        app.root_path,
        'data',
        'processed'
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

        file_path = os.path.join(
            processed_folder,
            filename
        )

        if os.path.isfile(file_path):

            try:
                df = pd.read_csv(file_path)
                df = df.fillna('')

                tables[key] = {
                    'title': table_titles[key],
                    'columns': df.columns.tolist(),
                    'rows': df.to_dict(orient='records')
                }

            except (
                OSError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError
            ):

                tables[key] = {
                    'title': table_titles[key],
                    'columns': [],
                    'rows': []
                }

        else:

            tables[key] = {
                'title': table_titles[key],
                'columns': [],
                'rows': []
            }

    # Load statistical hypothesis test results
    test_results = {}

    test_file = os.path.join(
        app.root_path,
        'outputs',
        'tables',
        'statistical_test_results.txt'
    )

    if os.path.isfile(test_file):

        try:
            with open(test_file, 'r', encoding='utf-8') as file:
                test_results['report'] = file.read()

        except OSError:
            test_results['report'] = (
                'Unable to read statistical test results.'
            )

    else:
        test_results['report'] = (
            'Statistical test results are not available yet.'
        )

    return render_template(
        'research/dashboard.html',
        tables=tables,
        test_results=test_results
    )

    # Load statistical hypothesis test results
    test_results = {}

    test_file = os.path.join(
        app.root_path,
        'outputs',
        'tables',
        'statistical_test_results.txt'
    )

    if os.path.isfile(test_file):
        try:
            with open(test_file, 'r', encoding='utf-8') as file:
                test_results['report'] = file.read()
        except OSError:
            test_results['report'] = 'Unable to read statistical test results.'
    else:
        test_results['report'] = 'Statistical test results are not available yet.'

        return render_template(
        'research/dashboard.html',
        tables=tables,
        test_results=test_results
    )

# --------------------------------------------------
# RUN ANALYSIS PIPELINE
# --------------------------------------------------

@app.route('/run-analysis', methods=['POST'])
@login_required
def run_analysis():

    try:

        pipeline_path = os.path.join(
            app.root_path,
            'analysis',
            'run_pipeline.py'
        )

        if not os.path.isfile(pipeline_path):

            flash(
                'Pipeline file was not found.',
                'error'
            )

            return redirect(
                url_for('research_dashboard')
            )

        result = subprocess.run(
            [sys.executable, pipeline_path],
            cwd=app.root_path,
            capture_output=True,
            text=True,
            timeout=300
        )

        if result.returncode == 0:

            flash(
                'Analysis completed successfully!',
                'success'
            )

        else:

            error_message = result.stderr[-1000:]

            flash(
                f'Analysis failed: {error_message}',
                'error'
            )

    except subprocess.TimeoutExpired:

        flash(
            'Analysis timed out. Please try again.',
            'error'
        )

    except Exception as error:

        flash(
            f'Analysis error: {error}',
            'error'
        )

    return redirect(
        url_for('research_dashboard')
    )


# --------------------------------------------------
# DATASET AND ANALYSIS VIEW
# --------------------------------------------------

@app.route('/research/dataset')
@login_required
def dataset_view():

    dataset_path = os.path.join(
        app.root_path,
        'data',
        'processed',
        'cams_cleaned_dataset.csv'
    )

    if not os.path.isfile(dataset_path):

        flash("Cleaned dataset file was not found.")

        return redirect(
            url_for('research_dashboard')
        )

    try:

        df = pd.read_csv(dataset_path)

        required_columns = [
            'timestamp',
            'latitude',
            'longitude',
            'surface_pressure_hpa',
            'co_near_surface_kg_kg',
            'temperature_near_surface_k',
            'near_surface_pressure_hpa',
            'max_temperature_increase_k',
            'inversion_detected',
            'valid_levels'
        ]

        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:

            flash(
                "Dataset is missing required columns: "
                + ", ".join(missing_columns)
            )

            return redirect(
                url_for('research_dashboard')
            )

        if df.empty:

            flash("The cleaned dataset contains no records.")

            return redirect(
                url_for('research_dashboard')
            )

        df['timestamp'] = pd.to_datetime(
            df['timestamp'],
            errors='coerce'
        )

        inversion = (
            df['inversion_detected']
            .astype(str)
            .str.strip()
            .str.lower()
        )

        inversion_count = inversion.isin(
            ['true', '1', 'yes']
        ).sum()

        non_inversion_count = inversion.isin(
            ['false', '0', 'no']
        ).sum()

        first_timestamp = (
            df['timestamp'].min().strftime('%Y-%m-%d %H:%M')
            if df['timestamp'].notna().any()
            else 'Unavailable'
        )

        last_timestamp = (
            df['timestamp'].max().strftime('%Y-%m-%d %H:%M')
            if df['timestamp'].notna().any()
            else 'Unavailable'
        )

        preview_df = df.head(10).copy()

        preview_df['timestamp'] = (
            preview_df['timestamp'].astype(str)
        )

        preview_df = preview_df.fillna('')

        return render_template(
            'research/dataset.html',
            total_records=len(df),
            total_columns=len(df.columns),
            inversion_count=int(inversion_count),
            non_inversion_count=int(non_inversion_count),
            first_timestamp=first_timestamp,
            last_timestamp=last_timestamp,
            columns=df.columns.tolist(),
            preview=preview_df.to_dict(orient='records')
        )

    except (
        OSError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ValueError
    ) as error:

        flash(
            f"Unable to read the cleaned dataset: {error}"
        )

        return redirect(
            url_for('research_dashboard')
        )


# --------------------------------------------------
# PROTECTED GRAPH FILES
# --------------------------------------------------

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
        os.path.join(
            app.root_path,
            'outputs',
            'static'
        ),
        filename
    )


# --------------------------------------------------
# PROTECTED ANIMATION FILES
# --------------------------------------------------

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
        os.path.join(
            app.root_path,
            'outputs',
            'animations'
        ),
        filename
    )


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------

@app.errorhandler(404)
def page_not_found(error):

    return render_template('404.html'), 404


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == '__main__':

    os.makedirs(
        app.instance_path,
        exist_ok=True
    )

    with app.app_context():
        db.create_all()

    app.run(
        debug=os.getenv(
            'FLASK_DEBUG',
            'false'
        ).lower() == 'true',
        port=5001
    )
