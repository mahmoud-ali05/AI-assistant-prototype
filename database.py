import sqlite3
import json
import os

def get_db_connection(db_path="university_assistant.db"):
    """Establish a connection to the SQLite database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # Access columns by name
    return conn

def init_db(db_path="university_assistant.db"):
    """Initialize the SQLite database and create tables if they do not exist."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    
    # Enable foreign keys
    cursor.execute("PRAGMA foreign_keys = ON;")
    
    # Create Courses table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Courses (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL
    );
    """)
    
    # Create Tasks table (Syllabus milestones)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        course_id TEXT NOT NULL,
        task_name TEXT NOT NULL,
        due_date TEXT NOT NULL,
        weight REAL NOT NULL,
        FOREIGN KEY (course_id) REFERENCES Courses (id) ON DELETE CASCADE
    );
    """)
    
    # Create Quizzes table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS Quizzes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        course_id TEXT NOT NULL,
        title TEXT NOT NULL,
        FOREIGN KEY (course_id) REFERENCES Courses (id) ON DELETE CASCADE
    );
    """)
    
    # Create QuizQuestions table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS QuizQuestions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        quiz_id INTEGER NOT NULL,
        question TEXT NOT NULL,
        options TEXT NOT NULL, -- JSON serialized list of strings
        correct_option INTEGER NOT NULL, -- Index of correct option (0-based)
        explanation TEXT NOT NULL,
        FOREIGN KEY (quiz_id) REFERENCES Quizzes (id) ON DELETE CASCADE
    );
    """)
    
    conn.commit()
    conn.close()

# --- Courses Operations ---

def add_course(course_id, course_name, db_path="university_assistant.db"):
    """Insert a new course into the database."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO Courses (id, name) VALUES (?, ?);", (course_id, course_name))
        conn.commit()
    except sqlite3.IntegrityError:
        # Course already exists, we can ignore or update
        cursor.execute("UPDATE Courses SET name = ? WHERE id = ?;", (course_name, course_id))
        conn.commit()
    finally:
        conn.close()

def get_courses(db_path="university_assistant.db"):
    """Retrieve all courses."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM Courses;")
    courses = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return courses

# --- Tasks Operations ---

def add_task(course_id, task_name, due_date, weight, db_path="university_assistant.db"):
    """Insert a new task/milestone for a course."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO Tasks (course_id, task_name, due_date, weight)
        VALUES (?, ?, ?, ?);
    """, (course_id, task_name, due_date, weight))
    conn.commit()
    conn.close()

def get_tasks(course_id, db_path="university_assistant.db"):
    """Retrieve all tasks for a specific course, ordered by due date."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM Tasks WHERE course_id = ? ORDER BY due_date ASC;", (course_id,))
    tasks = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return tasks

def delete_task(task_id, db_path="university_assistant.db"):
    """Delete a task by its ID."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM Tasks WHERE id = ?;", (task_id,))
    conn.commit()
    conn.close()

# --- Quiz Operations ---

def create_quiz(course_id, title, db_path="university_assistant.db"):
    """Create a new quiz record and return its ID."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO Quizzes (course_id, title) VALUES (?, ?);", (course_id, title))
    quiz_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return quiz_id

def add_quiz_question(quiz_id, question, options_list, correct_option, explanation, db_path="university_assistant.db"):
    """Add a question to a specific quiz."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    options_json = json.dumps(options_list)
    cursor.execute("""
        INSERT INTO QuizQuestions (quiz_id, question, options, correct_option, explanation)
        VALUES (?, ?, ?, ?, ?);
    """, (quiz_id, question, options_json, correct_option, explanation))
    conn.commit()
    conn.close()

def get_quizzes(course_id, db_path="university_assistant.db"):
    """Retrieve all quizzes for a specific course."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM Quizzes WHERE course_id = ?;", (course_id,))
    quizzes = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return quizzes

def get_quiz_questions(quiz_id, db_path="university_assistant.db"):
    """Retrieve all questions for a specific quiz, deserializing options JSON."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM QuizQuestions WHERE quiz_id = ?;", (quiz_id,))
    questions = []
    for row in cursor.fetchall():
        q_dict = dict(row)
        q_dict['options'] = json.loads(q_dict['options'])
        questions.append(q_dict)
    conn.close()
    return questions

# --- Admin Operations ---

def clear_course_data(course_id, db_path="university_assistant.db"):
    """Remove tasks, quizzes, and questions related to a specific course (cascading)."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")
    # Delete from Courses triggers cascading deletes on Tasks and Quizzes
    cursor.execute("DELETE FROM Courses WHERE id = ?;", (course_id,))
    conn.commit()
    conn.close()
