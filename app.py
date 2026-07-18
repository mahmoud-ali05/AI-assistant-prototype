import streamlit as st
import sqlite3
import json
import os
import datetime

# Import database and modules
import database as db
from rag_engine import SimpleTextSplitter, VectorStoreManager
from ai_orchestrator import AIOrchestrator

# Initialize database
DB_PATH = "university_assistant.db"
db.init_db(DB_PATH)

# Page configuration
st.set_page_config(
    page_title="AI University Student Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek CSS for Premium Aesthetics
st.markdown("""
<style>
    /* Global Page Styling */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Gradient Accent */
    .header-container {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.3);
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.025em;
    }
    .header-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 0.5rem;
        font-weight: 300;
    }

    /* Glassmorphic Metrics Card */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
        border-color: rgba(99, 102, 241, 0.4);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #6366f1;
    }
    .metric-label {
        font-size: 0.85rem;
        opacity: 0.7;
        margin-top: 0.25rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Elegant Tasks & Quiz Items */
    .timeline-item {
        background: rgba(255, 255, 255, 0.03);
        border-left: 4px solid #6366f1;
        padding: 1rem 1.5rem;
        margin-bottom: 0.8rem;
        border-radius: 0 12px 12px 0;
        transition: all 0.2s;
    }
    .timeline-item:hover {
        background: rgba(99, 102, 241, 0.05);
    }
    
    /* Quiz Box styling */
    .quiz-container {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 2rem;
        margin-top: 1rem;
    }
    
    /* Scrollbar tweak */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(99, 102, 241, 0.3);
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE INITIALIZATION -----------------

# 1. Initialize Courses
existing_courses = db.get_courses(DB_PATH)
if not existing_courses:
    # Seed default course so the app works instantly out of the box
    db.add_course("CS-101", "Introduction to Computer Science", DB_PATH)
    db.add_course("MATH-201", "Linear Algebra & Calculus", DB_PATH)
    # Seed some mock tasks for CS-101
    today = datetime.datetime.now()
    db.add_task("CS-101", "Lab Assignment 1: Python Basics", (today + datetime.timedelta(days=5)).strftime("%Y-%m-%d"), 10.0, DB_PATH)
    db.add_task("CS-101", "Midterm Written Exam", (today + datetime.timedelta(days=20)).strftime("%Y-%m-%d"), 30.0, DB_PATH)
    db.add_task("CS-101", "Final Team Project Submission", (today + datetime.timedelta(days=40)).strftime("%Y-%m-%d"), 40.0, DB_PATH)
    existing_courses = db.get_courses(DB_PATH)

if "courses" not in st.session_state:
    st.session_state.courses = existing_courses

# 2. Track Active Course ID
if "active_course_id" not in st.session_state:
    st.session_state.active_course_id = st.session_state.courses[0]["id"]

# 3. Track Chat History by Course ID
if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}

# Initialize chat for current course if missing
if st.session_state.active_course_id not in st.session_state.chat_history:
    st.session_state.chat_history[st.session_state.active_course_id] = [
        ("assistant", "Hello! I am your AI assistant for this course. Upload your study notes or syllabus, ask me questions about your class documents, or generate a review quiz!")
    ]

# 4. Interactive Quiz Session States
if "quiz_state" not in st.session_state:
    st.session_state.quiz_state = {
        "active_questions": [],
        "current_index": 0,
        "selected_option": None,
        "submitted": False,
        "score": 0,
        "completed": False,
        "quiz_id": None
    }


# ----------------- SIDEBAR CONFIGURATION -----------------

with st.sidebar:
    st.markdown("## 🎓 Course Workspace")
    
    # Course Selection Dropdown
    course_options = {c["id"]: f"{c['id']} - {c['name']}" for c in st.session_state.courses}
    selected_cid = st.selectbox(
        "Active Course",
        options=list(course_options.keys()),
        format_func=lambda x: course_options[x]
    )
    
    # Handle Course change
    if selected_cid != st.session_state.active_course_id:
        st.session_state.active_course_id = selected_cid
        # Reset Chat history context
        if selected_cid not in st.session_state.chat_history:
            st.session_state.chat_history[selected_cid] = [
                ("assistant", f"Hello! Welcome to {course_options[selected_cid]}. How can I help you study today?")
            ]
        # Reset active quiz state on course switch
        st.session_state.quiz_state = {
            "active_questions": [],
            "current_index": 0,
            "selected_option": None,
            "submitted": False,
            "score": 0,
            "completed": False,
            "quiz_id": None
        }
        st.rerun()

    # Add New Course Dialog
    with st.expander("➕ Add New Course", expanded=False):
        new_id = st.text_input("Course Code", placeholder="e.g. CS-202").strip()
        new_name = st.text_input("Course Name", placeholder="e.g. Data Structures").strip()
        if st.button("Create Course", use_container_width=True):
            if new_id and new_name:
                db.add_course(new_id, new_name, DB_PATH)
                st.session_state.courses = db.get_courses(DB_PATH)
                st.session_state.active_course_id = new_id
                st.success(f"Course {new_id} added!")
                st.rerun()
            else:
                st.warning("Please fill in both fields.")

    st.markdown("---")
    st.markdown("## ⚙️ AI Orchestration Setup")
    
    # Model Provider Selector
    api_provider = st.selectbox(
        "AI Provider",
        options=["Mock (Local Offline)", "Google Gemini", "OpenAI"],
        help="Select 'Mock' to run the app instantly without entering API keys."
    )
    
    # Set default model names based on provider
    if api_provider == "Google Gemini":
        api_key = st.text_input("Gemini API Key", type="password", help="Enter your Gemini API key.")
        model_name = st.selectbox("Model", ["gemini-1.5-flash", "gemini-1.5-pro"])
    elif api_provider == "OpenAI":
        api_key = st.text_input("OpenAI API Key", type="password", help="Enter your OpenAI API key.")
        model_name = st.selectbox("Model", ["gpt-3.5-turbo", "gpt-4-turbo", "gpt-4o"])
    else:
        # Mock Mode settings
        api_key = None
        model_name = "mock-model"
        st.info("💡 Mock Mode is enabled. The app generates local mock data offline.")

    # Initialize AI Orchestrator client
    provider_key = "Mock" if api_provider == "Mock (Local Offline)" else ("Gemini" if api_provider == "Google Gemini" else "OpenAI")
    orchestrator = AIOrchestrator(provider=provider_key, api_key=api_key, model_name=model_name)

    # Database Administration Tool
    st.markdown("---")
    with st.expander("⚠️ Danger Zone", expanded=False):
        st.write("Reset data for the active course:")
        if st.button("Clear Active Course Data", type="primary", use_container_width=True):
            db.clear_course_data(st.session_state.active_course_id, DB_PATH)
            
            # Clear vector store index
            v_manager = VectorStoreManager(st.session_state.active_course_id)
            v_manager.clear_course_store()
            
            # Reset UI states
            st.session_state.courses = db.get_courses(DB_PATH)
            if st.session_state.courses:
                st.session_state.active_course_id = st.session_state.courses[0]["id"]
            else:
                st.session_state.courses = []
                st.session_state.active_course_id = None
                
            st.session_state.chat_history = {}
            st.session_state.quiz_state = {
                "active_questions": [],
                "current_index": 0,
                "selected_option": None,
                "submitted": False,
                "score": 0,
                "completed": False,
                "quiz_id": None
            }
            st.success("Course deleted and database cleaned.")
            st.rerun()


# ----------------- MAIN UI CONTENT -----------------

# Beautiful Top Header Banner
st.markdown(f"""
<div class="header-container">
    <div class="header-title">🎓 AI University Student Assistant</div>
    <div class="header-subtitle">Active Workspace: <b>{course_options.get(st.session_state.active_course_id, 'No Active Course')}</b></div>
</div>
""", unsafe_allow_html=True)

# Main Navigation Tabs
tab_dashboard, tab_chat, tab_quiz = st.tabs([
    "📅 Study Schedule & Planner", 
    "💬 Context-Aware Study Chat", 
    "✏️ Interactive Quiz Engine"
])


# ==========================================
# TAB 1: STUDY SCHEDULE & PLANNER
# ==========================================
with tab_dashboard:
    st.markdown("### 📊 Study Planner Dashboard")
    
    # Fetch tasks
    tasks = db.get_tasks(st.session_state.active_course_id, DB_PATH)
    
    # Stat columns
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    
    total_weight = sum(t["weight"] for t in tasks)
    tasks_count = len(tasks)
    
    with col_stat1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{tasks_count}</div>
            <div class="metric-label">Parsed Milestones</div>
        </div>
        """, unsafe_allow_html=True)
    with col_stat2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_weight:.1f}%</div>
            <div class="metric-label">Syllabus Weight Documented</div>
        </div>
        """, unsafe_allow_html=True)
    with col_stat3:
        progress_color = "#22c55e" if total_weight >= 95 else ("#eab308" if total_weight > 50 else "#ef4444")
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: {progress_color}">{ "Ready" if total_weight >= 95 else "Incomplete" }</div>
            <div class="metric-label">Syllabus Coverage Status</div>
        </div>
        """, unsafe_allow_html=True)

    # Syllabus Parser Interface
    st.markdown("---")
    st.markdown("### 📝 Extract Milestones from Course Syllabus")
    
    col_input, col_info = st.columns([2, 1])
    with col_input:
        syllabus_text_input = st.text_area(
            "Paste syllabus guidelines / assignment list",
            placeholder="Paste syllabus syllabus chapters, exam dates, or assignments here...",
            height=200
        )
        
        uploaded_file = st.file_uploader("Or upload Syllabus Text File (.txt)", type=["txt"])
        if uploaded_file is not None:
            try:
                syllabus_text_input = uploaded_file.read().decode("utf-8")
            except Exception as e:
                st.error(f"Error reading file: {e}")
                
        if st.button("🚀 Extract & Populate Study Plan", type="primary"):
            if syllabus_text_input.strip():
                with st.spinner("LLM parsing syllabus content and extracting calendar milestones..."):
                    # Call LLM Parser
                    parsed_result = orchestrator.parse_syllabus(syllabus_text_input)
                    
                    if parsed_result and "tasks" in parsed_result:
                        tasks_added = 0
                        for task in parsed_result["tasks"]:
                            # Save directly into SQLite
                            db.add_task(
                                course_id=st.session_state.active_course_id,
                                task_name=task.get("task_name", "Milestone Assignment"),
                                due_date=task.get("due_date", datetime.datetime.now().strftime("%Y-%m-%d")),
                                weight=float(task.get("weight", 10.0)),
                                db_path=DB_PATH
                            )
                            tasks_added += 1
                        st.success(f"Success! Extracted and scheduled {tasks_added} milestones.")
                        st.rerun()
                    else:
                        st.error("Failed to parse syllabus. No valid tasks list could be extracted.")
            else:
                st.warning("Please paste some syllabus text first.")
                
    with col_info:
        st.markdown("""
        **How the Syllabus Parser works:**
        1. It submits the document to the structured LLM endpoint.
        2. The AI parses assignment names, percentages, and deadlines.
        3. All items are saved directly into the course database.
        
        *Example of Syllabus text:*
        > Course grade criteria: Homework 1 due 2026-09-10 (weight 15%), Midterm Examination on 2026-10-15 (weight 35%), and Final Project due 2026-12-05 (weight 50%).
        """)

    # Render Chronological Timeline
    st.markdown("---")
    st.markdown("### 📅 Chronological Task Timeline")
    
    if tasks:
        # Display Progress Bar of Weight
        progress_val = min(float(total_weight / 100.0), 1.0)
        st.progress(progress_val, text=f"Total Syllabus Weight Tracked: {total_weight:.1f}%")
        
        # Display Tasks in chronological card list
        for t in tasks:
            col_t_card, col_t_action = st.columns([6, 1])
            with col_t_card:
                due_dt = datetime.datetime.strptime(t["due_date"], "%Y-%m-%d")
                days_left = (due_dt - datetime.datetime.now()).days
                days_text = f"In {days_left} days" if days_left > 0 else (f"Due Today" if days_left == 0 else f"{abs(days_left)} days overdue")
                text_color = "#ef4444" if days_left < 3 else ("#eab308" if days_left < 7 else "#ffffff")
                
                st.markdown(f"""
                <div class="timeline-item">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span style="font-weight: 600; font-size: 1.1rem; color: #ffffff;">{t['task_name']}</span>
                            <br/>
                            <span style="font-size: 0.85rem; opacity: 0.6;">Due Date: {t['due_date']} &bull; <b>Weight: {t['weight']}%</b></span>
                        </div>
                        <div style="font-size: 0.9rem; font-weight: 500; color: {text_color};">
                            {days_text}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col_t_action:
                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                if st.button("🗑️ Delete", key=f"del_task_{t['id']}", use_container_width=True):
                    db.delete_task(t["id"], DB_PATH)
                    st.rerun()
    else:
        st.info("No study tasks scheduled yet. Paste/upload a syllabus above to generate your study timeline.")


# ==========================================
# TAB 2: COURSE MATERIAL & AI CHAT
# ==========================================
with tab_chat:
    st.markdown("### 💬 Context-Aware RAG Assistant")
    
    # Set up vector store manager
    vector_manager = VectorStoreManager(st.session_state.active_course_id)
    
    col_chat_main, col_chat_upload = st.columns([2, 1])
    
    with col_chat_upload:
        st.markdown("### 📥 Index Course Materials")
        doc_text_input = st.text_area(
            "Paste study documents / chapter summaries",
            placeholder="Paste text notes, key definitions, chapters summaries...",
            height=200
        )
        uploaded_notes = st.file_uploader("Or upload notes text file (.txt)", type=["txt"], key="notes_uploader")
        if uploaded_notes is not None:
            try:
                doc_text_input = uploaded_notes.read().decode("utf-8")
            except Exception as e:
                st.error(f"Error reading file: {e}")
                
        if st.button("⚡ Index Material", type="primary", use_container_width=True):
            if doc_text_input.strip():
                with st.spinner("Processing text and saving to vector store..."):
                    # Split text
                    splitter = SimpleTextSplitter()
                    chunks = splitter.split_text(doc_text_input)
                    
                    if chunks:
                        # Prepare index details
                        ids = [f"{st.session_state.active_course_id}_chunk_{hash(c)}_{idx}" for idx, c in enumerate(chunks)]
                        metadatas = [{"course_id": st.session_state.active_course_id, "timestamp": datetime.datetime.now().isoformat()} for _ in chunks]
                        
                        # Generate embeddings (if not Mock)
                        embeddings = None
                        if api_provider != "Mock (Local Offline)":
                            embeddings = []
                            for c in chunks:
                                emb = orchestrator.get_embedding(c)
                                embeddings.append(emb if emb else [0.0]*1536) # Fallback vector if api fails
                        
                        # Save
                        vector_manager.add_documents(chunks, metadatas, ids, embeddings)
                        st.success(f"Successfully processed and indexed {len(chunks)} text chunks!")
                    else:
                        st.warning("No clean text chunks could be created.")
            else:
                st.warning("Please paste or upload study text notes first.")
        
        st.markdown("""
        > **RAG Engine Details:**
        > Chat searches this indexed material for the top 2 relevant segments, which are fed directly to the LLM system instructions.
        """)

    with col_chat_main:
        st.markdown("### 🗣️ Ask your Course Assistant")
        
        # Display past history messages
        for role, text in st.session_state.chat_history[st.session_state.active_course_id]:
            with st.chat_message(role):
                st.markdown(text)
                
        # Chat input query
        if user_prompt := st.chat_input("Ask a question about your uploaded notes..."):
            # Display user prompt
            with st.chat_message("user"):
                st.markdown(user_prompt)
            # Add to state history
            st.session_state.chat_history[st.session_state.active_course_id].append(("user", user_prompt))
            
            # 1. Retrieve embeddings (if not Mock)
            query_embedding = None
            if api_provider != "Mock (Local Offline)":
                query_embedding = orchestrator.get_embedding(user_prompt)
                
            # 2. Retrieve top 2 chunks
            retrieved_items = vector_manager.similarity_search(user_prompt, k=2, query_embedding=query_embedding)
            retrieved_chunks = [item["text"] for item in retrieved_items]
            
            with st.spinner("Retrieving facts and generating context-constrained response..."):
                # 3. Call LLM
                response = orchestrator.chat_rag(
                    user_prompt, 
                    retrieved_chunks, 
                    st.session_state.chat_history[st.session_state.active_course_id][:-1] # past history (exclude user new message)
                )
                
            # Display response
            with st.chat_message("assistant"):
                st.markdown(response)
                # Display Sources in Expander
                if retrieved_items:
                    with st.expander("🔍 View Retrieved Sources (RAG)", expanded=False):
                        for idx, item in enumerate(retrieved_items):
                            st.markdown(f"**Source Chunk {idx+1}:**")
                            st.caption(item["text"])
                            
            # Add assistant to history
            st.session_state.chat_history[st.session_state.active_course_id].append(("assistant", response))
            st.rerun()


# ==========================================
# TAB 3: INTERACTIVE QUIZ ENGINE
# ==========================================
with tab_quiz:
    st.markdown("### ✏️ Interactive Study Quiz Engine")
    
    vector_manager = VectorStoreManager(st.session_state.active_course_id)
    
    # Check if we have active questions loaded in the session state
    q_state = st.session_state.quiz_state
    
    if not q_state["active_questions"]:
        # Standard Initial Panel
        st.markdown("##### Generate a review quiz from your indexed course materials.")
        
        # Load any existing quizzes from DB
        quizzes = db.get_quizzes(st.session_state.active_course_id, DB_PATH)
        
        col_new_quiz, col_existing_quiz = st.columns(2)
        
        with col_new_quiz:
            st.markdown("#### Option A: Create New Quiz")
            quiz_title_input = st.text_input("Quiz Title", placeholder="e.g. Midterm Preparation")
            
            if st.button("✨ Generate AI Quiz from Notes", type="primary", use_container_width=True):
                # We need indexed materials to make a quiz
                # Let's retrieve some document chunks from the course store
                # We'll pull a general summary query
                retrieved_chunks = vector_manager.similarity_search("core concept summary", k=3)
                
                if retrieved_chunks:
                    # Select a random text chunk to build questions on
                    chosen_chunk = random.choice(retrieved_chunks)["text"]
                    
                    with st.spinner("AI parsing document segment and crafting 3 multiple choice questions..."):
                        quiz_json = orchestrator.generate_quiz(chosen_chunk, quiz_title_input or "Study Quiz")
                        
                        if quiz_json and "questions" in quiz_json and len(quiz_json["questions"]) > 0:
                            # 1. Save quiz in DB
                            q_id = db.create_quiz(
                                course_id=st.session_state.active_course_id, 
                                title=quiz_title_input or f"AI Study Quiz ({datetime.datetime.now().strftime('%m/%d')})",
                                db_path=DB_PATH
                            )
                            
                            # 2. Save questions in DB
                            for q in quiz_json["questions"]:
                                db.add_quiz_question(
                                    quiz_id=q_id,
                                    question=q.get("question", "Mock Question"),
                                    options_list=q.get("options", ["A", "B", "C", "D"]),
                                    correct_option=int(q.get("correct_index", 0)),
                                    explanation=q.get("explanation", "No explanation provided."),
                                    db_path=DB_PATH
                                )
                                
                            # 3. Load into UI state
                            db_questions = db.get_quiz_questions(q_id, DB_PATH)
                            st.session_state.quiz_state = {
                                "active_questions": db_questions,
                                "current_index": 0,
                                "selected_option": None,
                                "submitted": False,
                                "score": 0,
                                "completed": False,
                                "quiz_id": q_id
                            }
                            st.success("Quiz generated successfully!")
                            st.rerun()
                        else:
                            st.error("Could not parse generated quiz schema. Please try again.")
                else:
                    st.warning("⚠️ No course materials indexed yet. Please go to the 'Context-Aware Study Chat' tab and index study documents first.")
        
        with col_existing_quiz:
            st.markdown("#### Option B: Load Saved Quiz")
            if quizzes:
                quiz_options = {q["id"]: q["title"] for q in quizzes}
                selected_qid = st.selectbox(
                    "Choose saved quiz", 
                    options=list(quiz_options.keys()), 
                    format_func=lambda x: quiz_options[x]
                )
                if st.button("🚀 Load Quiz", use_container_width=True):
                    db_questions = db.get_quiz_questions(selected_qid, DB_PATH)
                    st.session_state.quiz_state = {
                        "active_questions": db_questions,
                        "current_index": 0,
                        "selected_option": None,
                        "submitted": False,
                        "score": 0,
                        "completed": False,
                        "quiz_id": selected_qid
                    }
                    st.rerun()
            else:
                st.info("No saved quizzes found for this course yet.")
                
    else:
        # ACTIVE QUIZ INTERACTION SCREEN
        questions = q_state["active_questions"]
        curr_idx = q_state["current_index"]
        
        if q_state["completed"]:
            # RENDER COMPLETION SUMMARY
            st.balloons()
            st.markdown("""
            <div class="quiz-container" style="text-align: center;">
                <h2 style="color: #6366f1;">🎉 Quiz Completed!</h2>
            </div>
            """, unsafe_allow_html=True)
            
            score_percentage = (q_state["score"] / len(questions)) * 100
            
            st.metric(label="Your Score", value=f"{q_state['score']} / {len(questions)}", delta=f"{score_percentage:.1f}%")
            
            if st.button("🔄 Back to Quiz Dashboard", type="primary", use_container_width=True):
                # Reset state
                st.session_state.quiz_state = {
                    "active_questions": [],
                    "current_index": 0,
                    "selected_option": None,
                    "submitted": False,
                    "score": 0,
                    "completed": False,
                    "quiz_id": None
                }
                st.rerun()
                
        else:
            # RENDER ACTIVE QUESTION
            q_data = questions[curr_idx]
            
            st.markdown(f"#### Question {curr_idx + 1} of {len(questions)}")
            
            # Progress bar
            progress_ratio = (curr_idx) / len(questions)
            st.progress(progress_ratio)
            
            st.markdown(f"""
            <div class="quiz-container">
                <h4 style="margin: 0; color: #ffffff;">{q_data['question']}</h4>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br/>", unsafe_allow_html=True)
            
            # Render Option Choices (using radio index session states to protect state updates)
            # Create a selection block
            options = q_data["options"]
            
            # Use streamlit form or radio to prevent early submission
            selected_label = st.radio(
                "Choose the correct option:",
                options=options,
                index=q_state["selected_option"] if q_state["selected_option"] is not None else None,
                disabled=q_state["submitted"],
                key=f"q_{curr_idx}_opts"
            )
            
            if selected_label:
                q_state["selected_option"] = options.index(selected_label)
            
            st.markdown("<br/>", unsafe_allow_html=True)
            
            # Evaluation Buttons
            col_eval_btn, col_nav_btn = st.columns(2)
            
            with col_eval_btn:
                if not q_state["submitted"]:
                    if st.button("✔️ Submit Answer", type="primary", use_container_width=True):
                        if q_state["selected_option"] is not None:
                            q_state["submitted"] = True
                            if q_state["selected_option"] == q_data["correct_option"]:
                                q_state["score"] += 1
                            st.rerun()
                        else:
                            st.warning("Please make a selection first.")
                else:
                    correct_idx = q_data["correct_option"]
                    user_idx = q_state["selected_option"]
                    
                    if user_idx == correct_idx:
                        st.success(f"**Correct!** 🎉 Excellent job.")
                    else:
                        st.error(f"**Incorrect.** ❌ You selected: '{options[user_idx]}' but the correct answer is: '{options[correct_idx]}'.")
                        
                    with st.info():
                        st.markdown("**Explanation:**")
                        st.write(q_data["explanation"])
            
            with col_nav_btn:
                if q_state["submitted"]:
                    btn_text = "Finish Quiz" if curr_idx == len(questions) - 1 else "Next Question ➡️"
                    if st.button(btn_text, type="secondary", use_container_width=True):
                        if curr_idx == len(questions) - 1:
                            q_state["completed"] = True
                        else:
                            q_state["current_index"] += 1
                            q_state["selected_option"] = None
                            q_state["submitted"] = False
                        st.rerun()
