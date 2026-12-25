# Adversarial attacks on a traffic sign classifier

Project page (video, charts and results): https://talha-0.github.io/adversarial-traffic-signs/

I trained a MobileNetV3 Small model to read traffic signs, then attacked it with four white-box attacks. A change of at most 8/255 per pixel, which is hard to see, took test accuracy from 93.85% to 0.02%.

This was a solo lab for a graduate course at Hofstra University. The course gave the assignment description; the code is mine.

![Four signs before and after the targeted attack](images/before_after.png)

## Results

Test set: 12,630 images, 43 classes. All attacks use an L-infinity budget of 8/255. PGD uses a step size of 2/255 and 20 steps.

| Setting | Test accuracy |
|---|---|
| Clean | 93.85% |
| FGSM (one step) | 29.83% |
| Untargeted PGD (20 steps) | 0.02% |
| Targeted PGD, version 1 | 5.44% |
| Targeted PGD, version 2 | 29.73% |

The two targeted attacks push every sign toward one class, the 30 km/h speed limit. They differ only in the objective:

| Targeted attack | Eligible signs read as the target |
|---|---|
| Version 1 | 98.50% |
| Version 2 | 40.64% |

![Accuracy under each attack](images/accuracy_by_attack.png)

## What is in the notebook

`adversarial_attacks_gtsrb.ipynb` runs top to bottom:

1. Downloads the data and trains the classifier (10 epochs, best validation accuracy 99.77%).
2. Implements FGSM, untargeted PGD, and two versions of targeted PGD.
3. Measures accuracy under each attack and checks that every perturbation stays inside the 8/255 limit.
4. Plots original and attacked images side by side.

## Data

The German Traffic Sign Recognition Benchmark (GTSRB). The notebook downloads it with `torchvision.datasets.GTSRB`, so there is nothing to fetch by hand.

- Dataset page: https://benchmark.ini.rub.de/gtsrb_news.html
- torchvision loader: https://pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html

## Running it

The notebook was written in Google Colab on a T4 GPU. Open it in Colab, choose a GPU runtime, and run all cells. It needs `torch`, `torchvision`, `numpy`, `pandas` and `matplotlib`. The last cell zips the results and downloads them, which only works in Colab.

The seed is fixed at 42 for Python, NumPy and PyTorch. GPU runs are still not fully deterministic, so the accuracy figures can come out slightly different from the table above.

## Limits

These are white-box, digital attacks: the attacker has the model's weights and edits the pixels directly. A real camera system is harder to attack this way. The model here also has no defense, such as adversarial training.
