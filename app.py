import streamlit as st
import numpy as np
import time
import matplotlib.pyplot as plt
from engine import metropolis_step, get_lookup_table # Import your optimized code

# ---------------------------------------------------------
# 1. Page Configuration (The Look)
# ---------------------------------------------------------
st.set_page_config(page_title="Ising Model Architect", layout="wide")

st.title("🧲 High-Performance Ising Model Simulation")
st.markdown("""
**Architect's Dashboard:** Benchmarking **Numba JIT (C-Speed)** vs **Pure Python**.
This tool simulates Ferromagnetism (Phase Transitions) using the Metropolis Algorithm.
""")

# ---------------------------------------------------------
# 2. Sidebar Controls (The Inputs)
# ---------------------------------------------------------
with st.sidebar:
    st.header("Simulation Parameters")
    
    # Critical Temperature for 2D Ising is ~2.269
    temp = st.slider("Temperature (T)", 0.1, 5.0, 2.27, 0.01)
    
    grid_size = st.selectbox("Grid Size", [100, 200, 400, 800], index=1)
    
    speed = st.slider("Steps per Frame", 1, 50, 5)
    
    st.markdown("---")
    st.write("### Controls")
    
    # Button to Initialize/Reset
    if st.button("🔄 Reset / Initialize Grid"):
        st.session_state['grid'] = np.random.choice(
            np.array([-1, 1], dtype=np.int8), size=(grid_size, grid_size)
        )
        st.session_state['step_count'] = 0

# ---------------------------------------------------------
# 3. State Management (The "Architect" Logic)
# ---------------------------------------------------------
# Initialize session state if it doesn't exist
if 'grid' not in st.session_state:
    st.session_state['grid'] = np.random.choice(
        np.array([-1, 1], dtype=np.int8), size=(grid_size, grid_size)
    )
if 'step_count' not in st.session_state:
    st.session_state['step_count'] = 0

# ---------------------------------------------------------
# 4. The Loop (Real-time update)
# ---------------------------------------------------------
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Real-Time Visualization")
    # We use a placeholder to update the image without refreshing the page
    image_placeholder = st.empty()

with col2:
    st.subheader("Performance Metrics")
    fps_placeholder = st.empty()
    steps_placeholder = st.empty()

# Create the start button
run_btn = st.checkbox("🚀 Run Simulation")

# Pre-compute lookup table based on current slider value
lookup = get_lookup_table(temp)

if run_btn:
    # THE SIMULATION LOOP
    while True:
        start_time = time.time()
        
        # 1. Run the Physics Engine
        # We run multiple steps per frame to make it look faster visually
        for _ in range(speed):
            # Update the grid in-place (Memory Optimization)
            metropolis_step(st.session_state['grid'], lookup)
        
        # 2. Update Step Counter
        st.session_state['step_count'] += speed
        
        # 3. Render the Image
        # Convert -1/1 grid to 0/255 image for fast rendering
        # (This is faster than matplotlib)
        img_data = ((st.session_state['grid'] + 1) * 127.5).astype(np.uint8)
        image_placeholder.image(img_data, caption=f"T = {temp} | Grid: {grid_size}x{grid_size}", use_container_width=True)
        
        # 4. Calculate FPS
        frame_time = time.time() - start_time
        fps = 1.0 / (frame_time + 1e-9) # Avoid div by zero
        
        # 5. Update Metrics
        fps_placeholder.metric("FPS (Frames/Sec)", f"{fps:.1f}")
        steps_placeholder.metric("Total MC Steps", f"{st.session_state['step_count']}")
        
        # Small sleep to prevent browser freezing if it's TOO fast
        time.sleep(0.01) 
else:
    # Static view when paused
    img_data = ((st.session_state['grid'] + 1) * 127.5).astype(np.uint8)
    image_placeholder.image(img_data, caption="Simulation Paused", use_container_width=True)