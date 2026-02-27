import streamlit as st
import numpy as np
import time

# Import our numba-compiled function
from ising_2d import sweep_optimized, precompute_exp

# Configure the Streamlit page layout
st.set_page_config(page_title="2D Ising Model Heatmap", layout="wide")

st.title("2D Ising Model Real-Time Simulation")
st.markdown("Visualizing the ferromagnetic phase transition dynamically using Streamlit & Numba.")

# --- Sidebar Controls ---
st.sidebar.header("Simulation Parameters")

grid_size = st.sidebar.number_input(
    "Grid Size (N x N)", min_value=10, max_value=800, value=200, step=50
)

temperature = st.sidebar.slider(
    "Temperature (T)", 
    min_value=0.1, max_value=5.0, value=2.27, step=0.01,
    help="Critical temperature Tc is approx 2.269."
)

sweeps_per_frame = st.sidebar.slider(
    "Sweeps per Frame", min_value=1, max_value=100, value=5,
    help="How many full grid updates happen before the screen refreshes."
)

st.sidebar.markdown("---")
is_running = st.sidebar.toggle("Run Simulation", value=False)
reset_grid = st.sidebar.button("Reset Grid")

# --- Application State ---
# Initialize the board if it doesn't exist, we change the size, or the reset button is clicked
if 'grid' not in st.session_state or reset_grid or st.session_state.get('grid_size') != grid_size:
    # Allocate fixed memory np.int32 array of 1s and -1s randomly
    st.session_state.grid = np.random.choice(np.array([-1, 1], dtype=np.int32), size=(grid_size, grid_size))
    st.session_state.grid_size = grid_size
    st.session_state.last_time = time.perf_counter()

# --- Layout ---
col1, col2 = st.columns([3, 1])

with col1:
    # Placeholder for our animated heatmap
    heatmap_placeholder = st.empty()

with col2:
    # Placeholders for metrics to prevent page jumping
    st.subheader("Real-Time Metrics")
    mag_placeholder = st.empty()
    fps_placeholder = st.empty()

# --- Simulation Loop Logic ---
if is_running:
    # 1. Update the grid state using our highly optimized Numba function
    exp_vals = precompute_exp(temperature)
    for _ in range(sweeps_per_frame):
         sweep_optimized(st.session_state.grid, exp_vals)
    
    # 2. Compute performance metrics
    current_time = time.perf_counter()
    dt = current_time - st.session_state.last_time
    st.session_state.last_time = current_time
    
    # Avoid zero-division on the first frame
    fps = 1.0 / dt if dt > 0 else 0.0
    
    # 3. Compute physical metrics
    # Magnetization is the average of spin values (between -1 and 1)
    mag = np.mean(st.session_state.grid)
    
    # 4. Display Metrics
    mag_placeholder.metric("Magnetization", f"{mag:.4f}")
    fps_placeholder.metric("FPS (Frames/sec)", f"{fps:.1f}")
    
    # 5. Display the Heatmap using st.image (much faster than matplotlib in streamlit)
    # Convert [-1, 1] states to [0, 255] grayscale image values
    img_data = ((st.session_state.grid + 1) / 2 * 255).astype(np.uint8)
    heatmap_placeholder.image(img_data, use_container_width=True, clamp=True)
    
    # 6. Trigger the animation loop
    # We delay slightly to allow the browser frontend to catch up to the python backend
    time.sleep(0.01)
    st.rerun()

else:
    # When paused, just display the static grid and metrics
    st.session_state.last_time = time.perf_counter() # Reset timer to avoid huge dt spike when unpaused
    
    mag = np.mean(st.session_state.grid)
    mag_placeholder.metric("Magnetization", f"{mag:.4f}")
    fps_placeholder.metric("FPS", "Paused")
    
    img_data = ((st.session_state.grid + 1) / 2 * 255).astype(np.uint8)
    heatmap_placeholder.image(img_data, use_container_width=True, clamp=True)
