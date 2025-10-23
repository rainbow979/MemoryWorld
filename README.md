<p align="center">
  <h1 align="center">Learning 3D Persistent Embodied World Models</h1>
  <p align="center">
    NeurIPS 2025
  </p>
  <p align="center">
    <a href="https://rainbow979.github.io/">Siyuan Zhou</a>
    <a href="https://yilundu.github.io/">Yilun Du</a>,
    <a href="https://yyuncong.github.io/">Yuncong Yang</a>,
    <a href="https://www.leihan.org/">Lei Han</a>,
    <a href="https://peihaochen.github.io/">Peihao Chen</a>,
    <a href="https://sites.google.com/view/dyyeung">Dit-Yan Yeung</a>,
    <a href="https://people.csail.mit.edu/ganchuang">Chuang Gan</a>
  </p>
  <p align="center">
    <a href="https://arxiv.org/abs/2505.05495">
      <img src='https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=red' alt='Paper PDF'>
    </a>
  </p>
</p>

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


## Citation
If you find our work useful, please consider citing:
```bibtex
@article{zhou2025learning,
  title={Learning 3D Persistent Embodied World Models},
  author={Zhou, Siyuan and Du, Yilun and Yang, Yuncong and Han, Lei and Chen, Peihao and Yeung, Dit-Yan and Gan, Chuang},
  journal={arXiv preprint arXiv:2505.05495},
  year={2025}
}
```