
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import (
    InputRequired,
    Email,
    Length,
    EqualTo
)


class RegisterForm(FlaskForm):
    email = StringField(
        'Email',
        description="Your school email address",
        validators=[
            InputRequired(),
            Email(),
            Length(max=50)
        ]
    )

    password = PasswordField(
        'Password',
        validators=[
            InputRequired(),
            Length(
                min=8,
                message="Password must be at least 8 characters long."
            )
        ]
    )

    confirm_password = PasswordField(
        'Confirm Password',
        validators=[
            InputRequired(),
            EqualTo(
                'password',
                message="Passwords must match."
            )
        ]
    )

    submit = SubmitField('Register')


class LoginForm(FlaskForm):
    email = StringField(
        'Email',
        validators=[
            InputRequired(),
            Email()
        ]
    )

    password = PasswordField(
        'Password',
        validators=[
            InputRequired()
        ]
    )

    submit = SubmitField('Login')
