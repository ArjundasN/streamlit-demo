import streamlit as st
import re
from openai import OpenAI


# ==========================================
# OpenAI Client
# ==========================================

client = OpenAI(
    api_key=st.secrets["OPENAI_API_KEY"]
)


# ==========================================
# Common LLM Function
# ==========================================

def call_llm(prompt):

    response = client.responses.create(
        model="gpt-4o-mini",
        input=prompt
    )

    return response.output_text


# ==========================================
# Role Analysis Agent
# ==========================================

def role_analysis_agent(job_role):

    role_analysis_prompt = f"""
    You are an expert Job Role Analysis and Career Guidance Agent.

    Analyze the following job role:

    JOB ROLE:
    {job_role}

    Provide:
    1. Core skills required
    2. Important tools and technologies
    3. Common interview focus areas
    4. Typical beginner mistakes
    5. Exactly 3 learning recommendations
    6. Top 3 priorities to learn first

    Focus on practical, industry-relevant and
    interview-oriented information.
    """

    return call_llm(role_analysis_prompt)


# ==========================================
# Question Generator Agent
# ==========================================

def question_generator_agent(role_analysis):

    question_prompt = f"""
    You are an expert Technical Interview Question Generator.

    Generate interview questions strictly based on
    the following role analysis:

    ROLE ANALYSIS:
    {role_analysis}

    Generate exactly:

    - 5 Technical questions
    - 2 Scenario-based questions
    - 1 Behavioral question

    Rules:

    - Questions must strictly align with the role analysis.
    - Do not introduce unrelated topics.
    - Mix beginner and intermediate difficulty.
    - Avoid duplicate questions.

    Return exactly 8 numbered questions.
    """

    return call_llm(question_prompt)


# ==========================================
# Answer Evaluator Agent
# ==========================================

def answer_evaluator_agent(question, user_answer):

    evaluator_prompt = f"""
    You are an expert Technical Interview Coach.

    INTERVIEW QUESTION:
    {question}

    CANDIDATE ANSWER:
    {user_answer}

    Evaluate the candidate's answer.

    Provide:

    1. Score out of 10
    2. Strengths
    3. Gaps
    4. Improved model answer
    5. Exactly one improvement tip

    Be constructive, honest and supportive.

    IMPORTANT:
    If the candidate answer is empty or contains
    only whitespace:

    - Score: 0/10
    - State that no answer was provided.
    - Identify the missing answer as the primary gap.
    - Provide the correct model answer.
    - Give one improvement tip.
    """

    return call_llm(evaluator_prompt)


# ==========================================
# Parse Questions
# ==========================================

def parse_questions(questions_text):

    questions = []

    for line in questions_text.splitlines():

        line = line.strip()

        # Only accept lines starting with 1., 2., 3., etc.
        match = re.match(r"^\d+\.\s*(.*)", line)

        if match:
            question = match.group(1).strip()

            if question:
                questions.append(question)

    return questions


# ==========================================
# Streamlit UI
# ==========================================

st.title("🎯 AI Interview Coach")

st.write(
    "Practice technical interviews based on your target job role."
)


# ==========================================
# Initialize Session State
# ==========================================

if "started" not in st.session_state:
    st.session_state.started = False

if "role_analysis" not in st.session_state:
    st.session_state.role_analysis = None

if "questions" not in st.session_state:
    st.session_state.questions = []

if "current_question" not in st.session_state:
    st.session_state.current_question = 0

if "evaluations" not in st.session_state:
    st.session_state.evaluations = []


# ==========================================
# Job Role Input
# ==========================================

if not st.session_state.started:

    job_role = st.text_input(
        "Enter the job role",
        placeholder="e.g. AI Engineer"
    )

    if st.button("Start Interview"):

        if not job_role.strip():

            st.warning("Please enter a job role.")

        else:

            with st.spinner("Analyzing the job role..."):

                role_analysis = role_analysis_agent(job_role)

            with st.spinner("Generating interview questions..."):

                questions_text = question_generator_agent(
                    role_analysis
                )

            questions = parse_questions(questions_text)

            if len(questions) < 8:

                st.error(
                    "The question generator did not return 8 questions."
                )

            else:

                st.session_state.role_analysis = role_analysis
                st.session_state.questions = questions[:8]
                st.session_state.started = True
                st.session_state.current_question = 0

                st.rerun()


# ==========================================
# Interview Section
# ==========================================

else:

    current = st.session_state.current_question
    questions = st.session_state.questions

    # Interview completed
    if current >= len(questions):

        st.success("🎉 Interview completed!")

        st.subheader("Interview Summary")

        for i, evaluation in enumerate(
            st.session_state.evaluations,
            start=1
        ):

            with st.expander(f"Question {i}"):

                st.write(evaluation)

        if st.button("Start New Interview"):

            st.session_state.clear()

            st.rerun()


    else:

        question = questions[current]

        st.progress(
            (current + 1) / len(questions)
        )

        st.subheader(
            f"Question {current + 1} of {len(questions)}"
        )

        st.write(question)

        user_answer = st.text_area(
            "Your answer",
            key=f"answer_{current}",
            height=200
        )

        if st.button("Submit Answer"):

            if not user_answer.strip():

                st.warning(
                    "Please provide an answer before submitting."
                )

            else:

                with st.spinner(
                    "Evaluating your answer..."
                ):

                    evaluation = answer_evaluator_agent(
                        question,
                        user_answer
                    )

                st.session_state.evaluations.append(
                    evaluation
                )

                st.session_state.current_question += 1

                st.rerun()