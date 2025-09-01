# Datasets

MUST DO: Download and extract the GIST1M dataset from the source link and put into this folder HNSW/Datasets

This folder contains the GIST1M dataset used for benchmarking the Augmented HNSW.

### gist1M
- **Size**: 1,000,000 vectors
- **Dimension**: 960
- **Format**: .fvecs/.ivecs
- **Purpose**: High-dimensional benchmarking
- **Components**:
  - Base vectors: 1M vectors for indexing (3.6GB)
  - Query vectors: 1K vectors for testing (3.7MB)
  - Learning vectors: 500K vectors for parameter tuning (1.8GB)
  - Ground truth: Top-100 nearest neighbors for each query
- **Source**: http://corpus-texmex.irisa.fr/


## Dataset Format
  - `.fvecs`: Float vectors - `[int32 dim][dim × float32]...`
  - `.ivecs`: Integer vectors - `[int32 dim][dim × int32]...`

 
