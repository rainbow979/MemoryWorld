# Learning 3D Persistent Embodied World Models

## Installation

```bash
conda create -n xxx python=3.10
conda activate xxx
pip install -r requirements.txt
```


## Data Preparation

Install habitat environment following habitat-sim and habitat-lab.

```bash
python data/nav.py
```

## Training

```bash
# first training stage
bash scripts/habitat_camera.sh
# second training stage
bash scripts/habitat_map.sh
```
