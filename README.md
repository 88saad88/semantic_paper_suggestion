# Semantic Paper Suggestion (KL-based)

A local, command-line reading assistant that tracks your reading history and suggests new papers by maximizing Information Gain (KL Divergence).

## How it works

Instead of suggesting papers that are simply "similar" to what you've already read (which leads to echo chambers), this tool suggests papers that maximize **exploration and knowledge acquisition**. 

### 1. Semantic Quantification (Embeddings)
We use a local language model (`sentence-transformers/all-MiniLM-L6-v2`). When given the text of a paper (Title + Abstract), the model compresses the semantic meaning into a **dense 384-dimensional vector**. In this space, geometry corresponds to semantics:
- Two papers discussing similar concepts (e.g., Langevin Dynamics and SGLD) will have very close vectors.
- Papers from unrelated domains will be far apart.

### 2. Modeling the Reading Profile (Density Estimation)
Once you have read several papers, your history forms a scatter plot of points (vectors) in this 384-dimensional space.
The tool uses **Kernel Density Estimation (KDE)** with a Gaussian kernel to transform these discrete points into a continuous probability distribution: $P_{prior}(x)$.
This distribution represents your "current knowledge map": probability is high in semantic zones you've heavily explored, and low in unknown zones.

### 3. Calculating Information Gain (KL Divergence)
To recommend a new paper, the script fetches 50 recent papers from arXiv. For each candidate paper $c$ (which has its own semantic vector):
1. The tool simulates adding the paper to your reading history.
2. It recalculates the updated probability distribution: $P_{posterior}(x)$.
3. It then calculates the **Kullback-Leibler (KL) Divergence** between the new and old distributions:
   $$D_{KL}(P_{posterior} \parallel P_{prior}) = \mathbb{E}_{x \sim P_{posterior}} \left[ \log \frac{P_{posterior}(x)}{P_{prior}(x)} \right]$$

**The intuition:**
- If the candidate paper is *exactly the same kind of paper* you usually read, the new distribution $P_{posterior}$ will be almost identical to $P_{prior}$. The KL divergence will be close to **0** (no information gain, leading to an echo chamber).
- If the paper brings **new but connected concepts**, it will "warp" your knowledge distribution by adding probability mass to a new zone. The KL divergence will be **high** (strong information gain / semantic exploration).

The script then sorts the candidates and recommends the ones that maximize this $D_{KL}$.

## Setup

1. Ensure you have Python installed.
2. (Optional but recommended) Create a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   ```
3. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```

*Note: The first time you run the script, it will download the sentence-transformer weights (~90MB) from Hugging Face.*

## Usage

### 1. Add a paper to your history
Use the arXiv ID of the paper(s) you just read. You can add multiple papers at once by separating their IDs with a space:
```bash
python reader.py add 2604.20775 2404.07143 2310.11453
```
This fetches the metadata, computes the semantic embedding, and saves it to `reading_history.json`.

### 2. Get Recommendations
```bash
python reader.py recommend
```
This fetches the latest papers from arXiv, calculates the KL-Gain for each against your local reading history, and presents the top 3 recommendations that maximize information gain.

## Storage

Everything is stored locally in `reading_history.json`. No external databases or cloud synchronization are used (except hitting the arXiv API for metadata and the Hugging Face hub once for the model weights).
