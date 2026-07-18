import json
import re
import random
from datetime import datetime, timedelta

# Try importing OpenAI and Google GenAI libraries
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# --- Core LLM Orchestrator Class ---

class AIOrchestrator:
    def __init__(self, provider="Mock", api_key=None, model_name=None):
        self.provider = provider
        self.api_key = api_key
        self.model_name = model_name

        # Setup Clients
        self.openai_client = None
        if provider == "OpenAI" and api_key:
            if OPENAI_AVAILABLE:
                self.openai_client = OpenAI(api_key=api_key)
            self.model_name = model_name or "gpt-3.5-turbo"
            
        elif provider == "Gemini" and api_key:
            if GEMINI_AVAILABLE:
                genai.configure(api_key=api_key)
            self.model_name = model_name or "gemini-1.5-flash"

    # --- Embedding Generation (For Vector Store) ---

    def get_embedding(self, text):
        """
        Generate dense vector embeddings.
        Returns a list of floats (embedding) if real API is used, else None for Mock Mode.
        """
        if self.provider == "Mock" or not self.api_key:
            return None
            
        try:
            if self.provider == "OpenAI" and self.openai_client:
                # Use standard small embedding model
                model = "text-embedding-3-small"
                response = self.openai_client.embeddings.create(
                    input=[text],
                    model=model
                )
                return response.data[0].embedding
                
            elif self.provider == "Gemini" and GEMINI_AVAILABLE:
                # Use standard Gemini embedding model
                model = "models/text-embedding-004"
                result = genai.embed_content(
                    model=model,
                    content=text,
                    task_type="retrieval_document"
                )
                return result['embedding']
        except Exception as e:
            # Print error or log, fall back to None so the vector store uses word-overlap similarity
            print(f"Embedding Generation Error: {e}")
            return None
            
        return None

    # --- 1. Syllabus Parser (Structured JSON) ---

    def parse_syllabus(self, syllabus_text):
        """
        Extract tasks/milestones from syllabus text.
        Expected JSON output structure:
        {
          "tasks": [
            {"task_name": "Homework 1", "due_date": "2026-09-15", "weight": 10.0},
            {"task_name": "Midterm Exam", "due_date": "2026-10-20", "weight": 30.0}
          ]
        }
        """
        prompt = f"""
        Analyze the following university course syllabus text and extract a list of all graded academic milestones, assignments, tasks, projects, and exams.
        
        For each milestone, extract:
        1. "task_name": The name of the assignment, exam, or project.
        2. "due_date": The deadline in YYYY-MM-DD format. If only a week is specified (e.g. "Week 3"), estimate a reasonable date starting from today. If no date is found, use a reasonable sequence of deadlines separated by 2 weeks starting from today ({datetime.now().strftime('%Y-%m-%d')}).
        3. "weight": The percentage weight of this task towards the final grade (e.g., 15.0 for 15%). If the weight is not specified, assign a default percentage so the total weight of all parsed items is approximately 100%.

        You MUST respond in a strict JSON format with a single outer key "tasks" containing an array of these objects.
        Do not include any conversational text, markdown formatting blocks (like ```json), or explanations. Just return the raw JSON object.
        
        Syllabus Text:
        {syllabus_text}
        """
        
        if self.provider == "Mock" or not self.api_key:
            return self._mock_parse_syllabus(syllabus_text)

        try:
            if self.provider == "OpenAI" and self.openai_client:
                response = self.openai_client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are an expert academic syllabus parser. You always output valid, clean JSON matching the requested schema."},
                        {"role": "user", "content": prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1
                )
                raw_content = response.choices[0].message.content
                return self._clean_and_parse_json(raw_content)

            elif self.provider == "Gemini" and GEMINI_AVAILABLE:
                model = genai.GenerativeModel(self.model_name)
                response = model.generate_content(
                    prompt,
                    generation_config={"response_mime_type": "application/json"}
                )
                raw_content = response.text
                return self._clean_and_parse_json(raw_content)
                
        except Exception as e:
            print(f"Real LLM Syllabus Parsing failed: {e}. Falling back to Mock.")
            return self._mock_parse_syllabus(syllabus_text)

    # --- 2. RAG Context-Aware Chatbot ---

    def chat_rag(self, user_query, context_chunks, chat_history):
        """
        Context-aware conversational QA.
        Strict System Instructions:
        "Answer using only the provided context. If the answer is missing from the context, state that it cannot be found in the course materials."
        """
        system_instruction = (
            "You are a helpful AI University Student Assistant. You have access to course materials retrieved from the student's study documents.\n"
            "STRICT RULES:\n"
            "1. Answer the query USING ONLY the provided context chunks. Do not use outside knowledge or make up facts.\n"
            "2. If the answer is missing from the context, state exactly: 'I am sorry, but I cannot find that information in the course materials.'\n"
            "3. Keep your answers concise, clear, and academically structured."
        )

        context_str = "\n\n".join([f"[Context Chunk {i+1}]: {chunk}" for i, chunk in enumerate(context_chunks)])
        
        prompt = f"""
        ### Context Materials:
        {context_str}

        ### User Query:
        {user_query}
        """

        if self.provider == "Mock" or not self.api_key:
            return self._mock_chat_rag(user_query, context_chunks)

        try:
            if self.provider == "OpenAI" and self.openai_client:
                messages = [{"role": "system", "content": system_instruction}]
                # Append chat history (max last 6 messages)
                for role, text in chat_history[-6:]:
                    messages.append({"role": role, "content": text})
                messages.append({"role": "user", "content": prompt})

                response = self.openai_client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.2
                )
                return response.choices[0].message.content

            elif self.provider == "Gemini" and GEMINI_AVAILABLE:
                # Set up history and instructions
                model = genai.GenerativeModel(
                    model_name=self.model_name,
                    system_instruction=system_instruction
                )
                
                # Format chat history for Gemini API
                gemini_history = []
                for role, text in chat_history[-6:]:
                    role_mapped = "user" if role == "user" else "model"
                    gemini_history.append({"role": role_mapped, "parts": [text]})
                
                chat = model.start_chat(history=gemini_history)
                response = chat.send_message(prompt, generation_config={"temperature": 0.2})
                return response.text
                
        except Exception as e:
            print(f"Real LLM Chat failed: {e}. Falling back to Mock.")
            return self._mock_chat_rag(user_query, context_chunks)

    # --- 3. Interactive Quiz Generator (Structured JSON) ---

    def generate_quiz(self, text_chunk, quiz_title):
        """
        Generate 3 multiple-choice questions from a text chunk.
        Expected JSON output:
        {
          "questions": [
            {
              "question": "What is...?",
              "options": ["A", "B", "C", "D"],
              "correct_index": 1,
              "explanation": "Because..."
            },
            ...
          ]
        }
        """
        prompt = f"""
        Based on the course content text chunk provided below, generate exactly 3 multiple-choice questions (MCQs) for a quiz titled "{quiz_title}".
        
        Each question MUST have:
        1. "question": A clear, conceptual question.
        2. "options": A list of exactly 4 plausible option strings.
        3. "correct_index": The 0-based integer index of the correct option in your options list (0, 1, 2, or 3).
        4. "explanation": A detailed, educational explanation of why the correct option is right and the others are wrong.

        You MUST respond in a strict JSON format with a single outer key "questions" containing an array of these 3 question objects.
        Do not include any conversational text, markdown formatting blocks (like ```json), or explanations. Just return the raw JSON object.

        Course Text Chunk:
        {text_chunk}
        """

        if self.provider == "Mock" or not self.api_key:
            return self._mock_generate_quiz(text_chunk, quiz_title)

        try:
            if self.provider == "OpenAI" and self.openai_client:
                response = self.openai_client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a professional educational assessment designer. You always output valid, clean JSON matching the requested schema."},
                        {"role": "user", "content": prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.5
                )
                raw_content = response.choices[0].message.content
                return self._clean_and_parse_json(raw_content)

            elif self.provider == "Gemini" and GEMINI_AVAILABLE:
                model = genai.GenerativeModel(self.model_name)
                response = model.generate_content(
                    prompt,
                    generation_config={"response_mime_type": "application/json"}
                )
                raw_content = response.text
                return self._clean_and_parse_json(raw_content)
                
        except Exception as e:
            print(f"Real LLM Quiz Generation failed: {e}. Falling back to Mock.")
            return self._mock_generate_quiz(text_chunk, quiz_title)

    # --- Private Helper Methods & Mock Engines ---

    def _clean_and_parse_json(self, raw_str):
        """Strip markdown markers and parse string as JSON."""
        cleaned = raw_str.strip()
        # Remove ```json wrappers if present
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\n", "", cleaned)
            cleaned = re.sub(r"\n```$", "", cleaned)
        cleaned = cleaned.strip()
        return json.loads(cleaned)

    def _mock_parse_syllabus(self, text):
        """Simulates LLM syllabus parser with rule-based heuristics and fallback data."""
        tasks = []
        
        # Try to find date and weight matches using regex
        # Pattern like "Assignment 1 - Oct 12 - 15%"
        lines = text.split("\n")
        today = datetime.now()
        
        date_patterns = [
            r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d+',
            r'\d{1,2}/\d{1,2}',
            r'Week \d+'
        ]
        
        weight_pattern = r'(\d+)\s*%'
        
        item_count = 0
        for line in lines:
            if not line.strip() or len(line.strip()) < 5:
                continue
            
            # Simple check if line looks like an assignment line
            has_milestone_keyword = any(kw in line.lower() for kw in ["assignment", "homework", "quiz", "test", "exam", "project", "midterm", "final", "milestone"])
            
            if has_milestone_keyword:
                item_count += 1
                name = f"Parsed Milestone {item_count}"
                # Try to extract a clean title
                clean_title = re.sub(r'[\-\:\d%\/]+', '', line).strip()
                if 5 < len(clean_title) < 50:
                    name = clean_title
                
                # Extract weight
                weight_match = re.search(weight_pattern, line)
                weight = float(weight_match.group(1)) if weight_match else 10.0
                
                # Extract due date
                due_date_str = (today + timedelta(days=7 * item_count)).strftime('%Y-%m-%d')
                for pattern in date_patterns:
                    date_match = re.search(pattern, line, re.IGNORECASE)
                    if date_match:
                        # Dummy parser to set a future date
                        due_date_str = (today + timedelta(days=10 * item_count)).strftime('%Y-%m-%d')
                        break
                        
                tasks.append({
                    "task_name": name,
                    "due_date": due_date_str,
                    "weight": weight
                })
                
        # If the regex parsing yielded too little, generate standard mock timeline
        if len(tasks) < 2:
            tasks = [
                {"task_name": "Syllabus Acknowledgement Quiz", "due_date": (today + timedelta(days=4)).strftime('%Y-%m-%d'), "weight": 5.0},
                {"task_name": "Project Proposal Draft", "due_date": (today + timedelta(days=14)).strftime('%Y-%m-%d'), "weight": 10.0},
                {"task_name": "Homework Assignment 1", "due_date": (today + timedelta(days=28)).strftime('%Y-%m-%d'), "weight": 15.0},
                {"task_name": "Midterm Examination", "due_date": (today + timedelta(days=45)).strftime('%Y-%m-%d'), "weight": 30.0},
                {"task_name": "Final Class Project Submission", "due_date": (today + timedelta(days=70)).strftime('%Y-%m-%d'), "weight": 40.0}
            ]
            
        return {"tasks": tasks}

    def _mock_chat_rag(self, query, contexts):
        """Simulates context-aware retrieval and QA."""
        if not contexts:
            return "I am sorry, but I cannot find that information in the course materials. (No study materials are indexed for this course. Please upload notes in the Course Material tab first.)"

        query_lower = query.lower()
        
        # Check if the query asks for something in the context
        matched_chunks = []
        for chunk in contexts:
            # Basic term overlap scoring
            terms = [t for t in re.split(r'\W+', query_lower) if len(t) > 3]
            overlap = sum(1 for t in terms if t in chunk.lower())
            if overlap >= 2:
                matched_chunks.append((chunk, overlap))
                
        if matched_chunks:
            # Sort by overlap
            matched_chunks.sort(key=lambda x: x[1], reverse=True)
            best_chunk = matched_chunks[0][0]
            
            # Simulate a synthesis response based on the chunk
            return (
                f"**[Mock AI Response based on your course documents]**\n\n"
                f"Here is what I found in the course materials:\n\n"
                f"{best_chunk[:300]}...\n\n"
                f"For full details, please refer to the uploaded document sections displayed in the 'Sources' dropdown."
            )
            
        return "I am sorry, but I cannot find that information in the course materials. (No matching text segments were retrieved for your query keywords)."

    def _mock_generate_quiz(self, text, quiz_title):
        """Generates 3 mock MCQs from text details or general fallback templates."""
        # Look for noun definitions or key terms in text
        # Simple extraction of word sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        questions = []
        
        if len(sentences) >= 3:
            for i in range(3):
                sentence = sentences[min(i, len(sentences)-1)]
                # Mock a question asking to identify a key term or fill in the blank
                words = sentence.split()
                if len(words) > 8:
                    blank_word = max(words, key=len) # Pick longest word as key concept
                    question_text = sentence.replace(blank_word, "_______")
                    correct_opt = blank_word
                    options = [correct_opt, f"alternative_{random.randint(10,99)}", f"incorrect_{random.randint(10,99)}", "none of the above"]
                    random.shuffle(options)
                    correct_idx = options.index(correct_opt)
                    
                    questions.append({
                        "question": f"Based on the course text, fill in the blank: \"{question_text}\"",
                        "options": options,
                        "correct_index": correct_idx,
                        "explanation": f"The exact sentence from the material is: '{sentence}'. Therefore, '{correct_opt}' is the correct concept."
                    })
        
        # If we couldn't parse enough sentences, use high-quality educational fallbacks
        while len(questions) < 3:
            i = len(questions)
            topics = [
                ("active recall", "What is active recall?", ["Reviewing highlights repeatedly", "Testing yourself on concepts", "Summarizing text in writing", "Listening to lectures"], 1, "Active recall involves testing your brain to retrieve information rather than passively reviewing notes, which reinforces neural pathways."),
                ("spaced repetition", "Which technique helps combat the Ebbinghaus forgetting curve?", ["Spaced repetition", "Cramming overnight", "Group discussions", "Reading slides aloud"], 0, "Spaced repetition spaces out reviews of material over increasing intervals (e.g. 1 day, 3 days, 7 days) to lock info in long-term memory."),
                ("Feynman technique", "What is the core idea of the Feynman Technique?", ["Solving practice exams", "Teaching a concept in simple terms to a child", "Studying in 25-minute blocks", "Writing structured outlines"], 1, "The Feynman Technique suggests explaining a concept in the simplest possible terms (as if teaching a child) to identify gaps in your own understanding.")
            ]
            topic = topics[i]
            questions.append({
                "question": topic[1],
                "options": topic[2],
                "correct_index": topic[3],
                "explanation": topic[4]
            })
            
        return {"questions": questions}
