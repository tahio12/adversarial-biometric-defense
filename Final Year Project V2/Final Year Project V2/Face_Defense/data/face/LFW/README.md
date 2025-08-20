# LFW (Labeled Faces in the Wild) Dataset

## Dataset Information
- **Purpose**: Used for evaluating adversarial attacks (obfuscation & impersonation)
- **Content**: 13,233 face images of 5,749 individuals
- **Filtered**: Only identities with ≥2 images used (resulting in 1,680 subjects)

## Download Instructions

1. Visit the [LFW website](http://vis-www.cs.umass.edu/lfw/)
2. Download the dataset (no registration required):
   - Direct download link: [LFW.tgz](http://vis-www.cs.umass.edu/lfw/lfw.tgz) (173MB)
   - Alternative: [All images as .jpg in .tgz file](http://vis-www.cs.umass.edu/lfw/lfw-jpg.tgz)
3. Extract the dataset into this directory

## Automatic Download Script

You can use the following commands to download and extract LFW automatically:

```bash
# Windows (PowerShell)
Invoke-WebRequest -Uri "http://vis-www.cs.umass.edu/lfw/lfw.tgz" -OutFile "lfw.tgz"
tar -xzf lfw.tgz

# Linux/macOS
wget http://vis-www.cs.umass.edu/lfw/lfw.tgz
tar -xzf lfw.tgz
```

## Pre-processing Steps

1. Filter to keep only identities with 2 or more images (as per the paper)
2. Align faces using facial landmarks detection
3. Resize images to the same size as used for CASIA-WebFace processing

## Directory Structure after Download

```
LFW/
├── Aaron_Eckhart/
│   ├── Aaron_Eckhart_0001.jpg
│   └── ...
├── Aaron_Guiel/
│   ├── Aaron_Guiel_0001.jpg
│   └── ...
└── ...
```

## Note
The LFW dataset is in the public domain and can be used for research purposes. 