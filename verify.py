import os
import sys
import json
from datetime import datetime

# Add local path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import database as db
from rag_engine import SimpleTextSplitter, SimpleVectorStore, VectorStoreManager
from ai_orchestrator import AIOrchestrator

TEST_DB = "verify_test.db"
TEST_VS = "verify_vector_store.json"

def run_tests():
    print("==================================================")
    print("RUNNING SYSTEM VERIFICATION TESTS")
    print("==================================================")
    
    # Clean up any existing test files
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)
    if os.path.exists(TEST_VS):
        os.remove(TEST_VS)
        
    try:
        # 1. Test Database Initialization & CRUD
        print("\n1. Testing SQLite Database...")
        db.init_db(TEST_DB)
        print("   [OK] Database initialized successfully.")
        
        db.add_course("TEST-101", "Software Engineering Test", TEST_DB)
        courses = db.get_courses(TEST_DB)
        assert len(courses) == 1, "Failed to insert course"
        assert courses[0]["id"] == "TEST-101", "Course ID mismatch"
        print("   [OK] Course inserted and retrieved successfully.")
        
        db.add_task("TEST-101", "Unit Test 1", "2026-08-01", 20.0, TEST_DB)
        tasks = db.get_tasks("TEST-101", TEST_DB)
        assert len(tasks) == 1, "Failed to insert task"
        assert tasks[0]["task_name"] == "Unit Test 1", "Task name mismatch"
        print("   [OK] Tasks inserted and retrieved successfully.")
        
        # 2. Test Text Splitter
        print("\n2. Testing Text Splitter...")
        splitter = SimpleTextSplitter(chunk_size=100, chunk_overlap=20)
        sample_text = "This is sentence one. This is sentence two. This is sentence three. This is sentence four."
        chunks = splitter.split_text(sample_text)
        assert len(chunks) > 0, "No chunks generated"
        print(f"   [OK] Text split successfully into {len(chunks)} chunks.")
        
        # 3. Test Vector Store & Similarity Search (fallback mode)
        print("\n3. Testing SimpleVectorStore (Pure Python)...")
        store = SimpleVectorStore(TEST_VS)
        store.add_documents(
            texts=["Python is a programming language.", "Paris is the capital of France."],
            metadatas=[{"course_id": "TEST-101"}, {"course_id": "TEST-101"}],
            ids=["doc1", "doc2"]
        )
        # Verify persistence
        store2 = SimpleVectorStore(TEST_VS)
        assert len(store2.documents) == 2, "Persistence failed"
        print("   [OK] Documents written and persisted in Vector Store.")
        
        # Search match test
        results = store2.similarity_search("Which city is in France?", k=1, filter_metadata={"course_id": "TEST-101"})
        assert len(results) == 1, "No search result"
        assert "Paris" in results[0]["text"], f"Expected 'Paris' in result, got: {results[0]['text']}"
        print("   [OK] TF-IDF similarity search returned correct relevant document.")
        
        # 4. Test AI Orchestrator Mock Engines
        print("\n4. Testing AI Mock Orchestrator...")
        orch = AIOrchestrator(provider="Mock")
        
        # Test mock syllabus parser
        mock_syllabus = "Homework 1 is due next week worth 10%. The final exam is worth 40% on Week 12."
        parsed = orch.parse_syllabus(mock_syllabus)
        assert "tasks" in parsed and len(parsed["tasks"]) > 0, "Syllabus parsing failed"
        print("   [OK] Mock Syllabus Parser successfully returned tasks.")
        
        # Test mock chat rag
        chat_ans = orch.chat_rag("capital of France?", ["Paris is the capital of France."], [])
        assert "Paris" in chat_ans, "Chat RAG answer did not include facts"
        print("   [OK] Mock Chat RAG successfully answered user query with context.")
        
        # Test mock quiz generator
        quiz = orch.generate_quiz("Active recall is testing your brain.", "Recalls")
        assert "questions" in quiz and len(quiz["questions"]) == 3, "Quiz generation failed"
        print("   [OK] Mock Quiz Generator successfully produced 3 MCQs.")
        
        print("\n==================================================")
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("==================================================")
        
    except Exception as e:
        print(f"\nTEST FAILURE: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        # Clean up files
        if os.path.exists(TEST_DB):
            os.remove(TEST_DB)
        if os.path.exists(TEST_VS):
            os.remove(TEST_VS)

if __name__ == "__main__":
    run_tests()
