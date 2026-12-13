# AI-Based Maze Solver & Pathfinding Visualizer

**Course:** Artificial Intelligence  
**Program / Section:** BSAI-3D (BS Artificial Intelligence)  
**Project Type:** Semester Project  

### Group Members
| Group Member | Roll Number |
| :--- | :---: |
| Muhammad Ghulam Mouhiuddin | 205 |
| Muhammad Haseeb Akhter | 215 |
| Moiez Ali Khan | 250 |

**Submitted To:** Philemon Phlip  

---

## Overview
The **AI-Based Maze Solver & Pathfinding Visualizer** is an interactive Python and Streamlit application that models 2D grid navigation as a formal **state-space search problem**. Users can construct mazes manually or generate procedural labyrinths/weighted terrains, animate how uninformed and informed AI agents explore the state space step by step, and run head-to-head performance benchmarks.

## Implemented Algorithms
1. **Breadth-First Search (BFS)** — Uninformed search using a FIFO queue; guarantees shortest step count on unweighted grids.
2. **Depth-First Search (DFS)** — Uninformed search using a LIFO stack; explores branches deeply with cycle detection.
3. **Uniform-Cost Search (UCS)** — Uninformed search expanding lowest accumulated path cost $g(n)$ via a min-priority queue; supports both uniform and weighted cells.
4. **Greedy Best-First Search** — Informed search guided purely by heuristic $h(n)$ (Manhattan or Euclidean distance).
5. **A* Search** — Informed search combining path cost and heuristic estimate via $f(n) = g(n) + h(n)$ for optimal, efficient pathfinding.

## Project Structure
```text
AI_Maze_Solver_Project/
├── app.py                          # Main Streamlit web application & UI
├── algorithms/
│   ├── __init__.py                 # Package exports
│   └── search_algorithms.py        # BFS, DFS, UCS, Greedy Best-First, A* implementations
├── utils/
│   ├── __init__.py                 # Utility exports
│   ├── maze_generator.py           # Recursive backtracker, random walls & weighted terrain
│   └── visualizer.py               # Interactive Plotly grid heatmap renderer
├── tests/
│   └── test_algorithms.py          # Automated unit tests for correctness & optimality
├── requirements.txt                # Python dependencies
└── README.md                       # Setup & usage documentation
```

## How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

3. **Run unit tests (optional verification):**
   ```bash
   python -m unittest discover -s tests
   ```
