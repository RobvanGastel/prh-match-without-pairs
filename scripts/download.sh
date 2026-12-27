#!/bin/bash
# Download Flickr30k, TextCaps and VizWiz-Captions to data/raw
set -e
get() { curl -fL --retry 5 -C - --create-dirs -o "data/raw/$2" "$1"; }

FLICKR=https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main
get $FLICKR/flickr30k-images.zip flickr30k/flickr30k-images.zip
get $FLICKR/flickr_annotations_30k.csv flickr30k/flickr_annotations_30k.csv

TEXTCAPS=https://dl.fbaipublicfiles.com/textvqa
get $TEXTCAPS/images/train_val_images.zip textcaps/train_val_images.zip
for split in train val; do
    get $TEXTCAPS/data/textcaps/TextCaps_0.1_$split.json textcaps/$split.json
done

VIZWIZ=https://vizwiz.cs.colorado.edu/VizWiz_final
get $VIZWIZ/caption/annotations.zip vizwiz/annotations.zip
for split in train val; do
    get $VIZWIZ/images/$split.zip vizwiz/$split.zip
done
