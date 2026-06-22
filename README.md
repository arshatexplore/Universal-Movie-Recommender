# Universal Movie Recommendation Engine

A standalone, mathematics-driven recommendation pipeline built natively in Python. This engine performs content-based filtering on a global dataset comprising over 10,000+ Hollywood and Bollywood titles, mapping textual plot summaries directly into high-dimensional vector spaces.

Instead of calling heavy black-box deep learning models or third-party web APIs, this project models contextual similarity natively using spatial geometry.

---

## Core Operational Workflow

1. **Vector Space Mapping:** Plot overviews are tokenized and vectorized into a 5,000-dimensional matrix using dynamic bag-of-words text mining. Universal English stop-words are dynamically filtered out during processing.
2. **Geometric Proximity Evaluation:** Rather than computing traditional Euclidean distance (which degrades rapidly in sparse high-dimensional data arrays), the system evaluates structural alignment by calculating the Cosine Similarity angle ($\theta$) between vectors.
3. **Case-Insensitive Indexing:** Built-in standardization handles loose text streams natively. Inputs like `3 Idiots`, `3 idiots`, or `3 IDIOTS` resolve accurately to the exact matrix index.
4. **Dynamic Feature Scaling:** Raw viewer metrics are parsed and dynamically mapped down onto an intuitive, human-readable 5-star star rating display layer.

---

## Technical Stack

* **Environment:** Python 3.x
* **Data Matrices:** Pandas & NumPy (High-performance array operations and alignment)
* **Mathematical Operations:** Scikit-Learn (Vectorization and spatial metrics computation)

---

## Getting Started

1. Clone this repository to your local system environment.
2. Place your comprehensive movies data block inside the root directory as `TMDB 10000 Movies Dataset.csv`.
3. Set up the foundational computing environment:

```bash
   pip install -r requirements.txt

   Execute the interactive engine:
   
python app.py

 ## Critical Engineering Takeaways
 
1 Memory Matrix Management: Resolved architectural exceptions involving sparse matrix computations and out-of-memory overhead limits during similarity calculations.

2 Fail-Safe Processing: Implemented fail-safe operations via dynamic fillna parameters to maintain array integrity against unmapped dataset null strings.

3 Stream Exception Handling: Handled real-time user exceptions smoothly to maintain a continuous processing loop without standard fatal execution crashes.