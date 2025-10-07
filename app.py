import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# --- 1. RULE-BASED EXPERT SYSTEM (RBES) ---
# (The rules logic remains the same)
RULES = [
    {"condition": lambda user: user["goal"] == "Strength" and user["level"] == "Beginner", "action": {"plan_type": "Full-Body", "frequency": "3 days/week", "focus": "Compound Lifts"}},
    {"condition": lambda user: user["goal"] == "Strength" and user["level"] == "Advanced", "action": {"plan_type": "Upper/Lower Split", "frequency": "4+ days/week", "focus": "Hypertrophy and Strength"}},
    {"condition": lambda user: user["goal"] == "Weight Loss", "action": {"plan_type": "HIIT and Strength", "focus": "Calorie Expenditure"}},
    {"condition": lambda user: user["equipment"] == "Bodyweight Only", "action": {"exercise_type": "Bodyweight", "suggestion": "Circuit training is effective."}},
    {"condition": lambda user: user["time"] == "30 Minutes", "action": {"intensity": "High", "style": "Supersets or Circuits"}},
    {"condition": lambda user: "Knee Sensitivity" in user.get("injuries", []), "action": {"safety_warning": "Avoid high-impact exercises and deep squats.", "gam_query_enhancement": "safe exercises for knee sensitivity"}},
    {"condition": lambda user: "Shoulder Pain" in user.get("injuries", []), "action": {"safety_warning": "Avoid overhead pressing.", "gam_query_enhancement": "safe exercises for shoulder pain"}},
]

def run_expert_system(user_profile):
    actions = {}
    for rule in RULES:
        if rule["condition"](user_profile):
            actions.update(rule["action"])
    return actions

# --- 2. GENERATIVE AI with Local RAG ---
# Use Streamlit's caching to load the model only once
@st.cache_resource
def load_rag_system(corpus_path='corpus.txt'):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus = [para.strip() for para in f.readlines() if para.strip()]
    corpus_embeddings = model.encode(corpus)
    return model, corpus, corpus_embeddings

def retrieve_and_generate(query, top_k=2):
    model, corpus, corpus_embeddings = load_rag_system()
    query_embedding = model.encode([query])
    similarities = cosine_similarity(query_embedding, corpus_embeddings)[0]
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    retrieved_docs = [corpus[i] for i in top_indices]
    return "\n\n".join(retrieved_docs)

# --- 3. VISUALIZATION MODULE ---
# This function now returns matplotlib figures instead of saving them
def create_visualizations(rbes_actions):
    # Chart 1: Pie Chart for Workout Split
    plan_type = rbes_actions.get("plan_type", "General")
    if "Full-Body" in plan_type:
        labels, sizes = ['Full Body Workout'], [100]
    elif "Split" in plan_type:
        labels, sizes = ['Upper Body', 'Lower Body', 'Rest/Cardio'], [40, 40, 20]
    else:
        labels, sizes = ['High-Intensity', 'Strength', 'Rest'], [50, 30, 20]

    fig1, ax1 = plt.subplots()
    ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#66b3ff','#99ff99','#ffcc99'])
    ax1.axis('equal')
    ax1.set_title('Weekly Workout Plan Split', pad=20)

    # Chart 2: Bar Chart for Exercise Focus
    focus = rbes_actions.get("focus", "General")
    if "Compound" in focus:
        categories, values = ['Compound', 'Isolation', 'Warm-up'], [60, 25, 15]
    elif "Calorie" in focus:
        categories, values = ['HIIT Cardio', 'Metabolic Work', 'Core'], [50, 40, 10]
    else:
        categories, values = ['Strength', 'Cardio', 'Flexibility'], [50, 30, 20]

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.bar(categories, values, color=['#ff9999','#66b3ff','#99ff99'])
    ax2.set_ylabel('Percentage of Effort (%)')
    ax2.set_title('Recommended Exercise Focus')
    ax2.set_ylim(0, 100)

    return fig1, fig2

# --- 4. STREAMLIT UI ---
st.set_page_config(layout="wide")
st.title("🤖 Intelligent Exercise Planner")

# --- User Input in the Sidebar ---
st.sidebar.header("Tell Us About Yourself")
goal = st.sidebar.selectbox("Primary Fitness Goal:", ["Strength", "Weight Loss", "Flexibility", "Endurance"])
level = st.sidebar.selectbox("Experience Level:", ["Beginner", "Intermediate", "Advanced"])
equipment = st.sidebar.radio("Available Equipment:", ["Bodyweight Only", "Dumbbells", "Full Gym"])
time = st.sidebar.radio("Time per Session:", ["30 Minutes", "60 Minutes", "90+ Minutes"])
injuries = st.sidebar.multiselect("Any Injuries or Sensitivities?", ["Knee Sensitivity", "Shoulder Pain", "Back Pain"])

# --- Generate Plan Button ---
if st.sidebar.button("Generate My Plan", type="primary"):
    user_profile = {
        "goal": goal,
        "level": level,
        "equipment": equipment,
        "time": time,
        "injuries": injuries
    }

    # --- Step 1: Run RBES ---
    rbes_actions = run_expert_system(user_profile)

    # --- Step 2: Formulate GAM query ---
    gam_query = f"{level} {goal} workout with {equipment}"
    if "gam_query_enhancement" in rbes_actions:
        gam_query += f" including {rbes_actions['gam_query_enhancement']}"

    # --- Step 3: Run RAG System ---
    with st.spinner('Generating detailed guidance...'):
        gam_response = retrieve_and_generate(gam_query)

    # --- Step 4: Create Visualizations ---
    fig1, fig2 = create_visualizations(rbes_actions)

    # --- Step 5: Display the full plan ---
    st.header("Your Personalized Exercise Plan")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📋 Expert System Summary")
        for key, value in rbes_actions.items():
            if key != "gam_query_enhancement":
                st.markdown(f"- **{key.replace('_', ' ').title()}:** {value}")
        
        st.pyplot(fig1)

    with col2:
        st.subheader("🧠 AI Generated Guidance")
        st.info(gam_response)
        st.pyplot(fig2)

else:
    st.info("Please fill out your profile in the sidebar and click 'Generate My Plan'.")