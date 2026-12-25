# PML
Peng Hu, Yang Qin, Yuanbiao Gou, Yunfan Li, Mouxing Yang and Xi Peng*,[Probabilistic Multimodal Learning with von Mises-Fisher Distributions](https://ijcai-preprints.s3.us-west-1.amazonaws.com/2025/2595.pdf), The 34th International Joint Conference on Artificial Intelligence (IJCAI-25), 2025. (PyTorch Code)

## Abstract
Multimodal learning is pivotal for the advancement of artificial intelligence, enabling machines to integrate complementary information from diverse data sources for holistic perception and understanding. Despite significant progress, existing methods struggle with challenges such as noisy inputs, noisy correspondence, and the inherent uncertainty of multimodal data, limiting their reliability and robustness. To address these issues, this paper presents a novel Probabilistic Multimodal Learning framework (PML) that models each data point as a von Mises-Fisher (vMF) distribution, effectively capturing intrinsic uncertainty and enabling robust fusion. Unlike traditional Gaussian-based models, PML learns directional representation with a concentration parameter to quantify reliability directly, enhancing stability and interpretability. To enhance discrimination, we propose a von Mises-Fisher Prototypical Contrastive Learning paradigm (vMF-PCL), which projects data onto a hypersphere by pulling within-class samples closer to their class prototype while pushing between-class prototypes apart, adaptively learning the reliability estimations. Building upon the estimated reliability, we develop a Reliable Multimodal Fusion mechanism (RMF) that dynamically adjusts the contribution and conflict of each modality, ensuring robustness against noisy data, noisy correspondence, and uncertainty. Extensive experiments on nine benchmarks demonstrate the superiority of PML, consistently outperforming 14 state-of-the-art methods. Code is available at https://github.com/XLearning-SCU/2025-IJCAI-PML.

## Framework
<h4>Figure 1. Overview of our Probabilistic Multimodal Learning (PML) framework. First, PML utilizes modality-specific backbones to project the data into a latent space. Then, PML projects each point into a distribution described by a mean direction (µ) and a concentration parameter (κ), enabling intrinsic uncertainty estimation. To obtain discriminative directional representations, PML exploits vMF-based prototype contrastive learning to maximize the agreement between the data and the corresponding class prototype in the latent hypersphere.
</h4> 
<img src=img/framework.png class='center' \>

## Usage
To train a model on Scene, just run main_vMF.py:
```bash
python main_vMF.py --dataset Scene
```

You can get outputs as follows:
```
...
Epoch:185 ====> loss: 0.2188 best acc: 0.8194 acc: 0.8049
Epoch:190 ====> loss: 0.2505 best acc: 0.8194 acc: 0.8161
Epoch:195 ====> loss: 0.2406 best acc: 0.8194 acc: 0.8105
Epoch:200 ====> loss: 0.2476 best acc: 0.8194 acc: 0.8138
***************************************
***************************************
2 0.8439
1 0.8395
4 0.8328
8 0.8317
5 0.8294
7 0.8294
3 0.8283
0 0.8227
6 0.8216
9 0.8194
Acc : 82.99 ± 0.73
***************************************
***************************************
Namespace(num_layer=3, batch_size=32, epochs=200, lr=0.0001, times=10, mid_dim=1024, dataset='Scene', bert_model='bert-base-uncased', data_path='./dataset/', drop_img_percent=0.0, max_seq_len=512, n_workers=8, noise_rate=0.0, nc_rate=0.0, task_type='classification', backbone=False, eval=False, beta=0.2, interval=5, num_views=3, dims=array([[20],
       [59],
       [40]]), num_classes=15)
```

## Comparison with the State-of-the-Art
Table 1. Accuracy (\%) performance on normal test sets. The best and second-best results are in bold and underlined, respectively.
| Methods                                |         Handwritten        |           MSRC-V1          |           NUSOBJ           |         Fashion-MV         |           Scene15          |           LandUse          |          Leaves100         |
|----------------------------------------|:--------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|
| DUA-Nets <span style="color: #888888">(AAAI’21)</span> |         98.10±0.32        |         84.67±3.03        |         27.75±0.00        |         91.08±0.17        |         65.01±1.55        |         45.24±1.85        |         90.31±1.25        |
| TMC <span style="color: #888888">(ICLR’21)</span>    |         98.51±0.15        |         91.70±2.70        |         38.77±0.81        |         95.40±0.40        |         67.71±0.30        |         31.69±3.93        |         86.81±2.20        |
| ETMC <span style="color: #888888">(TPAMI’22)</span>  |         98.75±0.00        |         92.86±3.01        |         44.23±0.76        |         96.21±0.36        |         71.61±0.28        |         43.52±3.19        |         91.44±2.39        |
| TMDL-OA <span style="color: #888888">(AAAI’22)</span>   |         98.55±0.45        |         95.00±1.67        |         27.88±0.67        |         86.52±0.04        |         75.57±0.02        |         25.02±2.10        |         75.28±3.57        |
| DFTMC <span style="color: #888888">(CVPR’22)</span>  |         98.75±0.39        |         96.90±2.14        |             -             |             -             |         63.10±3.60        |         34.95±1.69        |         69.92±2.54        |
| DCP-CV <span style="color: #888888">(TPAMI’22)</span> |         97.91±0.59        |         92.86±2.61        |         32.19±9.48        |         97.96±0.16        |         76.70±2.15        |         71.71±2.09        |         95.62±1.38        |
| DCP-CG <span style="color: #888888">(TPAMI’22)</span>  |   <ins>99.00±0.47</ins>   |         95.24±3.69        |         43.65±1.10        |         98.11±0.23        |   <ins>77.79±1.73</ins>   |   <ins>75.74±0.98</ins>   |   <ins>98.19±0.46</ins>   |
| UIMC <span style="color: #888888">(CVPR’23)</span>     |         98.25±0.00        |   <ins>98.81±1.19</ins>   |         43.42±0.12        |         98.13±0.13        |         77.70±0.00        |         57.95±0.61        |         95.31±0.71        |
| QMF <span style="color: #888888">(ICML’23)</span>     |         98.72±0.48        |         97.86±1.28        |         38.13±0.73        |         98.93±0.32        |         68.58±1.49        |         47.86±2.55        |         95.69±1.25        |
| ECML <span style="color: #888888">(AAAI’24)</span>    |         98.72±0.39        |         94.05±1.60        |         39.10±0.74        |         95.25±0.46        |         76.19±0.12        |         60.10±2.01        |         92.53±1.94        |
| TMNR <span style="color: #888888">(IJCAI’24)</span>  |         97.20±0.63        |         94.05±3.24        |         34.52±0.85        |         94.10±0.50        |         68.10±1.15        |         27.38±1.88        |         90.13±1.53        |
| CCML <span style="color: #888888">(MM’24)</span>    |         97.60±0.62        |         96.90±2.39        |         41.43±0.71        |         95.16±0.41        |         73.02±1.44        |         44.86±2.03        |         97.72±0.92        |
| PDF <span style="color: #888888">(ICML’24)</span>  |         98.40±0.37        |         97.14±1.78        |   <ins>46.78±0.33</ins>   |   <ins>98.95±0.19</ins>   |         70.25±1.21        |         45.17±2.66        |         98.03±0.71        |
| PML <span style="color: #888888">(Ours)</span>   |       **99.32±0.45**      |       **99.52±0.95**      |       **49.16±0.38**      |       **99.10±0.22**      |       **82.70±0.86**      |       **82.05±1.36**      |       **99.91±0.14**      |


Table 2. Accuracy (\%) performance on noisy test sets. The best and second-best results are in bold and underlined, respectively.
| Methods                                |         Handwritten        |           MSRC-V1          |           NUSOBJ           |         Fashion-MV         |           Scene15          |           LandUse          |          Leaves100         |
|----------------------------------------|:--------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|:--------------------------:|
| DUA-Nets <span style="color: #888888">(AAAI’21)</span> |         87.16±0.34        |         78.57±4.45        |         25.64±0.25        |         83.03±0.18        |         26.18±1.31        |         37.22±0.56        |         65.62±2.19        |
| TMC <span style="color: #888888">(ICLR’21)</span>      |         92.76±0.15        |         86.20±4.90        |         36.00±0.78        |         84.76±0.78        |         42.27±1.61        |         19.67±1.88        |         70.25±2.55        |
| ETMC <span style="color: #888888">(TPAMI’22)</span>    |         93.85±1.26        |         87.14±4.54        |         40.45±0.81        |         86.48±1.05        |         56.90±1.70        |         36.05±2.50        |         74.19±1.74        |
| TMDL-OA <span style="color: #888888">(AAAI’22)</span>  |         92.45±0.05        |         84.52±2.20        |         27.02±0.75        |         74.55±0.07        |         48.42±1.02        |         21.71±1.83        |         62.28±3.70        |
| DFTMC <span style="color: #888888">(CVPR’22)</span>    |        53.65±20.07        |        60.24±23.45        |             -             |             -             |         36.01±2.78        |         7.88±0.94         |         1.10±0.12         |
| DCP-CV <span style="color: #888888">(TPAMI’22)</span>  |         97.91±0.80        |         84.76±7.00        |         28.10±7.80        |   <ins>92.72±2.41</ins>   |         66.22±2.12        |         59.98±1.93        |         76.94±1.36        |
| DCP-CG <span style="color: #888888">(TPAMI’22)</span>  |   <ins>98.20±0.56</ins>   |         90.00±1.78        |         38.61±1.29        |         90.38±2.17        |         66.44±0.32        |   <ins>61.83±2.48</ins>   |         79.06±1.22        |
| UIMC <span style="color: #888888">(CVPR’23)</span>     |         97.78±0.24        |   <ins>96.90±1.09</ins>   |         41.72±0.31        |         89.71±0.25        |   <ins>68.25±0.47</ins>   |         50.43±0.46        |   <ins>80.25±1.05</ins>   |
| QMF <span style="color: #888888">(ICML’23)</span>      |         97.52±0.86        |         95.95±1.52        |         35.62±0.90        |         92.69±0.78        |         59.53±1.63        |         40.17±2.67        |         77.47±1.46        |
| ECML <span style="color: #888888">(AAAI’24)</span>     |         94.52±0.79        |         90.00±2.78        |         36.51±0.76        |         84.10±0.88        |         56.97±0.52        |         50.31±1.81        |         74.88±1.89        |
| TMNR <span style="color: #888888">(IJCAI’24)</span>    |         92.78±1.01        |         90.71±4.19        |         30.88±0.58        |         85.76±0.81        |         60.00±1.43        |         23.95±1.92        |         74.09±1.99        |
| CCML <span style="color: #888888">(MM’24)</span>       |         93.22±1.09        |         94.29±2.18        |         37.38±0.65        |         83.84±1.01        |         62.08±1.34        |         37.76±1.93        |         78.87±2.31        |
| PDF <span style="color: #888888">(ICML’24)</span>      |         94.35±1.21        |         94.52±3.02        |   <ins>43.57±0.36</ins>   |         90.73±0.53        |         58.75±1.03        |         39.40±1.94        |         76.34±1.26        |
| PML <span style="color: #888888">(Ours)</span>         |       **98.77±0.48**      |       **97.86±2.49**      |       **47.11±0.51**      |       **96.33±0.21**      |       **72.63±1.28**      |       **71.93±2.14**      |       **89.69±1.50**      |

## Citation
If you find PML useful in your research, please consider citing:
```
@inproceedings{hu2025PML,
   title={Probabilistic Multimodal Learning with von Mises-Fisher Distributions},
   author={Hu, Peng and Qin, Yang and Gou, Yuanbiao and Li, Yunfan and Yang, Mouxing and Peng, Xi},
   booktitle={The 34th International Joint Conference on Artificial Intelligence (IJCAI-25)},
   year={2025},
}
```
