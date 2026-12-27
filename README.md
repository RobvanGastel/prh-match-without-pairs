# Aligning Image and Text Embeddings Without Pairs

This repository matches the embedding spaces of image encoders and text encoders that were trained separately, without using a single image-text pair. It takes a set of images and a set of texts that do not belong together, and finds the map between them from the shape of both spaces alone.

Schnaus et al. (2026) showed that this is possible, but on many datasets their search ends at a wrong map. Such a search matches clusters, and a wrong matching of clusters can look better than the correct one. The method in this repository keeps many different starting points and judges them on single items:

1. **Pool.** Several encoders per side are combined into one space (Yin et al., 2026).
2. **Propose.** Clusters of images and texts are matched by how similar they are to each other. Two searches turn the matchings into 30 candidate maps.
3. **Choose.** Every candidate is refined by alternating between matching items with optimal transport and refitting the map. A score on held-out items picks the best one.
4. **Finish.** The best map is refined on all items. For retrieval, canonical correlation analysis (CCA) on the final matching replaces the rotation.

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
    algorithm/    the aligner, both searches, the refinement and the settings
    model/        the frozen encoders and the pooling
    data/         the datasets and the split without pairs
scripts/          download the data, embed it, and probe a map with your own photo
experiments/      one script for every experiment of the paper
```

## Data
Every experiment reads one file with embeddings per dataset. For COCO the embeddings are published, about 40 GB.

```bash
python scripts/prepare_coco.py --output data/coco.pt
```

The other datasets are embedded here. Access to the DINOv3 weights has to be [requested](https://github.com/facebookresearch/dinov3). Qwen3-Embedding-8B needs a GPU with 24 GB of memory.

```bash
bash scripts/download.sh                  # Flickr30k, TextCaps and VizWiz
python scripts/download_openimages.py     # Open Images with spoken descriptions
python scripts/download_cc12m.py          # CC12M with web text and model descriptions

WEIGHTS="dinov3_l=weights/dinov3_vitl16.pth dinov3_h=weights/dinov3_vith16plus.pth"
for name in flickr30k textcaps vizwiz openimages; do
    python scripts/extract.py --dataset $name --root data/raw/$name --output data/$name.pt --weights $WEIGHTS
done
for text in web short long; do
    python scripts/extract.py --dataset cc12m --text $text --root data/raw/cc12m --output data/cc12m_$text.pt --weights $WEIGHTS
done
```

## Try a photo
`scripts/probe.py` shows what a map sees in one photo: the captions that match best, and a heatmap for every query.

```bash
python scripts/probe.py --image photo.jpg --weights weights/dinov3_vitl16.pth --query dog bicycle
```

The first run fits a map without pairs, which takes 13 to 35 minutes on a GPU, and stores it in `output/maps/`. After that a photo takes seconds, also without a GPU. The captions come from the test set of `--data`, by default Flickr30k.

**Flags**
- --image (str): Any photo.
- --query (str, several): Words or phrases for the heatmaps, no heatmap without it.
- --captions (int): The number of captions, 0 for none.
- --data (str): The dataset for the map and the captions. The COCO file has no caption texts, so use it with `--captions 0 --image_encoder dinov2_g`.

The colours are scaled per heatmap, so a query that is not in the photo also gets a bright spot. The cosine above the heatmap shows how good the match is. Words that fit almost every caption, such as "person", are hard to localise.

## Experiments
Every script does one run on one dataset and one seed, and writes a file to `output/`. The paper uses seeds 30 to 33.

| Script | Question | In the paper |
|---|---|---|
| `main_results.py` | How well does the method work, compared with a map from true pairs? | Table 2 |
| `consensus_align.py` | How well does ConsensusAlign work on the same split? | Table 2 |
| `wasserstein_procrustes.py` | How well does the method of Schnaus et al. work on the same split, with one encoder per side? | Table 2 |
| `drift.py` | What does refinement keep of the map from true pairs? | Table 1, Figure 1 |
| `pairs_needed.py` | How many true pairs does a start need? | Table 1, Figure 1 |
| `cluster_score.py` | Does the cluster score prefer the correct matching? | Table 1 |
| `ablation.py` | What does every part of the method add? | Table 3 |
| `cross_dataset.py` | Does it work when images and texts come from different datasets? | Table 4 |
| `content_shift.py` | Does the search fail because both sides show different things? | Table 5 |
| `localisation.py` | Does a map fitted on whole images find objects inside them, compared with ClearCLIP? | Figure 5, Table B6 |
| `look_alikes.py` | Do photos with a look-alike on the text side break the search? | Table C1 |

```bash
python experiments/main_results.py --data data/flickr30k.pt --seed 30
python experiments/ablation.py --data data/flickr30k.pt --variant item_search --seed 30
python experiments/look_alikes.py --data data/cc12m_short.pt --remove look_alikes --threshold 0.9 --seed 30
python experiments/cross_dataset.py --data data/flickr30k.pt --text_data data/cc12m_short.pt --seed 30
python experiments/content_shift.py --data data/flickr30k.pt --shift 0.4 --seed 30
python experiments/content_shift.py --data data/flickr30k.pt --text_data data/cc12m_short.pt --topics 500 --seed 30

# Heatmaps on ADE20K or VOC 2012. The map is fitted first if it is not in output/maps/
python scripts/prepare_regions.py --dataset ade20k --root data/raw/ADEChallengeData2016 --output data/ade20k_regions.pt
python experiments/localisation.py --data data/cc12m_short.pt --regions data/ade20k_regions.pt --weights weights/dinov3_vitl16.pth --seed 30

# COCO uses the setting of Yin et al. (2026)
python experiments/main_results.py --data data/coco.pt --image_encoder dinov2_g --max_items 20000 --seed 30

# Tables with the mean over all seeds
python experiments/summarize.py
```

**Flags**
- --data (str): The embeddings of the dataset.
- --image_encoder, --text_encoder (str): The pair of encoders to test. The method always fits on all encoders in the file.
- --max_items (int): Limit on the number of images and texts to fit on.
- --seed (int): The seed for the split and the solver.
- --output (str): The folder for the results.

Recall@5 in percent on held-out pairs, mean over seeds 30 to 33. The maps are fitted on several encoders per side and tested with DINOv3-L and MPNet, or DINOv2-G and MPNet on COCO.

| Data | ConsensusAlign | Ours, rotation | Ours, CCA | Fitted on pairs, rotation | Fitted on pairs, CCA |
|---|---:|---:|---:|---:|---:|
| Open Images, spoken descriptions | 15.4 | 32.4 | **37.0** | 43.1 | 53.3 |
| TextCaps | 0.4 | 29.0 | **33.3** | 50.8 | 61.3 |
| VizWiz | 8.9 | 29.0 | **32.4** | 50.5 | 59.6 |
| COCO | 39.5 | 46.7 | **55.4** | 57.4 | 69.8 |
| Flickr30k | 22.3 | 61.8 | **72.3** | 87.4 | 93.8 |
| CC12M, long descriptions | 0.1 | 70.5 | **76.9** | 79.3 | 87.5 |
| CC12M, short descriptions | 0.2 | 63.8 | **69.8** | 74.1 | 82.5 |
| CC12M, web text | 3.0 | 32.5 | **37.0** | 44.2 | 51.6 |

**When it works, and when it does not:**
- Images and texts have to show the same things, about equally often. With images from one dataset and texts from another the search failed in all 16 runs. Within Flickr30k it also failed when 40% of the topics differed between both sides.
- Use several encoders per side. With one encoder per side only two of 19 settings worked on all four seeds.
- VizWiz is borderline. Rounding differences between GPUs can change the start that the search finds, and repeated runs of one seed worked only half of the time.

The table was made with the research code that this repository was rewritten from.

## Citing
If you reference or use the codebase in your research, please cite:

```
@misc{2026unpaired_align,
    title={When Can Image and Text Spaces Be Matched Without Pairs?},
    author={Van Gastel, Rob},
    year={2026}
}
```

## References
Schnaus, D., Dagès, T., Cremers, D., Wang, X., & Isola, P. (2026). Shared Geometry As A Rosetta Stone: Cross-Modal Alignment Without Paired Data (arXiv:2610.09411). arXiv. https://arxiv.org/abs/2610.09411

Yin, X., et al. (2026). From Pairwise to Collective: Encoder Collections Make Unpaired Vision-Language Alignment Reliable (arXiv:2611.28753). arXiv. https://arxiv.org/abs/2611.28753
