<h1 align="center">Feedforward Gaussian Splatting for 3D Outdoor Novel View Synthesis</h1>

## Framework

<img src=".\assets\newframework.png">

Our framework takes surround-view images as input. A **Pose Network** estimates camera motion, while a **Depth Network** produces depth maps from image features. The depth maps are fed into a **Gaussian Network** that predicts per-pixel Gaussian parameters (μ, Σ, α, c). To handle dynamic objects, we introduce **Patch + Positional Embeddings** and **Pose Embeddings** processed by a **Transformer** and **Decoder** to predict a **Binary Motion Mask**, which filters moving objects during rendering.

## Results

<img src=".\assets\compare.png">

Qualitative comparison between the [DrivingForward](https://github.com/fangzhou2000/DrivingForward) baseline (left) and our method (right). Our approach produces sharper details with reduced artifacts around dynamic objects.

### Quantitative Evaluation

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|--------|--------|---------|
| DrivingForward (Baseline) | 21.670 | 0.727 | 0.259 |
| **Ours** | **22.883** | **0.767** | **0.231** |

## 🚧 Status

This project is part of an ongoing thesis. More updates and improvements are coming soon.

## Acknowledgements

This project is built upon [DrivingForward](https://github.com/fangzhou2000/DrivingForward) (Tian et al., AAAI 2025).

```
@inproceedings{tian2025drivingforward,
      title={DrivingForward: Feed-forward 3D Gaussian Splatting for Driving Scene Reconstruction from Flexible Surround-view Input}, 
      author={Qijian Tian and Xin Tan and Yuan Xie and Lizhuang Ma},
      booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
      year={2025}
}
```
