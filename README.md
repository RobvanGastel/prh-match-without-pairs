# Aligning Image and Text Embeddings Without Pairs

This repository matches the embedding spaces of image encoders and text encoders that were trained separately, without using a single image-text pair. It takes a set of images and a set of texts that do not belong together, and finds the map between them from the shape of both spaces alone. The blog post [Matching Images and Text Without a Single Pair](https://robvangastel.github.io/match-without-pairs/) explains the method and the results.

Schnaus et al. (2026) showed that this is possible with GeoWarP, but on many datasets it ends at a wrong map. It matches clusters many times and averages the matchings into one start. A wrong matching of clusters can look better than the correct one, and the average can lose a correct matching. The method in this repository, **SinkSieve**, keeps every matching as its own start and judges the starts on single items:

1. **Split.** A random quarter of the images and texts is held out. There are no pairs in either part.
2. **GeometricInit\*.** Clusters of images and texts are matched by how similar they are to each other, as in GeoWarP, but 512 times and without the average. Every matching gives its own rotation.
3. **SuccessiveHalving.** All rotations are refined for a few rounds. The better half stays and gets twice as many rounds, until 16 are left (Jamieson and Talwalkar, 2016). A score on the held-out items decides, and picks the best one at the end.
4. **Refine.** The best rotation is refined on all items, six times in a row. Every round matches the items softly with Sinkhorn (Cuturi, 2013) and refits the rotation to the matches.

Several encoders per side can be pooled into one space first (Yin et al., 2026). This is optional, but more reliable. For retrieval, canonical correlation analysis (CCA) on the final matching can replace the rotation.

Pairs are only used to measure the result.

## Setup
Install the packages using the `requirements.txt` file.

```bash
# using conda
conda create --name align python=3.11
conda activate align
# Install the package for unpaired_align imports
pip install -e .
```

## Usage
The aligner works on any embeddings. The images and texts can have a different number of items and dimensions.

```python
from unpaired_align import UnpairedAligner

aligner = UnpairedAligner()
alignment = aligner.fit(
    images={"dinov2_g": image_embeddings, "dinov3_l": more_image_embeddings},
    texts={"mpnet": text_embeddings},
)

# Compare new images and texts with a cosine similarity, here with one encoder per side
x, y = alignment.embed({"dinov3_l": new_images}, {"mpnet": new_texts}, "dinov3_l", "mpnet")
```

The code is organised as follows.

```
unpaired_align/
    algorithm/    the aligner, the search, the refinement and the settings
    model/        the frozen encoders and the pooling
    data/         the datasets and the split without pairs
scripts/          download the data and embed it
experiments/      one script for every experiment
```

## Experiments
Every script does one run on one dataset and one seed, and writes a file to `output/`. The results use seeds 30 to 33.

| Script | Question |
|---|---|
| `main_results.py` | How well does SinkSieve work, compared with a map from true pairs? |
| `consensus_align.py` | How well does ConsensusAlign work on the same split? |
| `wasserstein_procrustes.py` | How well does GeoWarP by Schnaus et al. work on the same split, with one encoder per side? |
| `drift.py` | What does refinement keep of the map from true pairs? |
| `pairs_needed.py` | How many true pairs does a start need? |
| `cluster_score.py` | Does the cluster score prefer the correct matching? |
| `transfer.py` | How well does a rotation from the true pairs of one dataset work on another? |
| `localisation.py` | Does a map fitted on whole images find objects inside them, compared with ClearCLIP? |

The scripts in `figures/` turn these files into a table and two figures. They need all four seeds. 

## Results
The method and all results are explained in the blog post [Matching Images and Text Without a Single Pair](https://robvangastel.github.io/match-without-pairs/).

The table shows the Recall@5 in percent on held-out pairs, averaged over four seeds. Higher is better.

| Dataset | GeoWarP | SinkSieve, one encoder | ConsensusAlign | SinkSieve | SinkSieve, CCA | True pairs | True pairs, CCA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open Images | 0.1 | 25.6 | 15.4 | 32.1 | **36.5** | 43.1 | 53.3 |
| TextCaps | 11.4 | 28.5 | 0.4 | 30.6 | **35.1** | 50.8 | 61.3 |
| VizWiz | 2.5 | 30.8 | 8.9 | 33.9 | **38.6** | 50.5 | 59.6 |
| COCO | 9.9 | 25.3 | 39.5 | 46.7 | **55.3** | 57.4 | 69.8 |
| Flickr30k | 0.9 | 1.3 | 22.3 | 55.9 | **65.0** | 87.4 | 93.8 |
| CC12M, long | 0.2 | 66.5 | 0.1 | 71.0 | **77.5** | 79.3 | 87.5 |
| CC12M, short | 0.0 | 59.9 | 0.2 | 64.8 | **71.0** | 74.1 | 82.5 |
| CC12M, web text | 4.7 | 29.8 | 3.0 | 30.0 | **34.2** | 44.2 | 51.6 |

GeoWarP and "SinkSieve, one encoder" match with one encoder per side, and the other methods pool several. All are tested with DINOv3-L and MPNet, or DINOv2-G and MPNet on COCO. Bold marks the best result without pairs. The settings of SinkSieve were chosen after seeing results on these datasets, so this is not an independent test.

## Citing
If you reference or use the codebase in your research, please cite:

```
@article{vangastel2026pairs,
  title  = "Matching Images and Text Without a Single Pair",
  author = "van Gastel, Rob",
  year   = "2026",
  month  = "Dec",
  url    = "https://robvangastel.github.io/match-without-pairs/"
}
```

## References
Cuturi, M. (2013). Sinkhorn Distances: Lightspeed Computation of Optimal Transport (arXiv:1306.0895). arXiv. https://arxiv.org/abs/1306.0895

Jamieson, K., & Talwalkar, A. (2016). Non-stochastic Best Arm Identification and Hyperparameter Optimization (arXiv:1502.07943). arXiv. https://arxiv.org/abs/1502.07943

Schnaus, D., Dagès, T., Cremers, D., Wang, X., & Isola, P. (2026). Shared Geometry As A Rosetta Stone: Cross-Modal Alignment Without Paired Data (arXiv:2610.09411). arXiv. https://arxiv.org/abs/2610.09411

Yin, X., et al. (2026). From Pairwise to Collective: Encoder Collections Make Unpaired Vision-Language Alignment Reliable (arXiv:2611.28753). arXiv. https://arxiv.org/abs/2611.28753
