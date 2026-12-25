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

## Defended model

A flu shot shows your body a weakened virus so it learns to fight the real one. Adversarial training does the same thing for a model. During training, every batch of signs is attacked first, and the model learns from the attacked images instead of the clean ones.

I trained two models in one run with the same data, seed and settings, 10 epochs each:

- **Standard model:** trained on normal images, the same way as above.
- **Defended model:** PGD adversarial training. Each batch is attacked with 7 PGD steps (budget 8/255, step 2/255, random start) before the model learns from it.

Then I ran the same four attacks on both models, on all 12,630 test images. Each attack is made against the model it is tested on.

| Setting | Standard model | Defended model |
|---|---|---|
| Clean | 93.75% | 68.89% |
| FGSM (one step) | 29.26% | 44.58% |
| Untargeted PGD (20 steps) | 0.02% | 35.30% |
| Targeted PGD, version 1 | 5.26% | 47.24% |
| Targeted PGD, version 2 | 33.00% | 68.31% |

| Targeted attack | Standard model: eligible signs read as the target | Defended model: eligible signs read as the target |
|---|---|---|
| Version 1 | 98.89% (11,053 of 11,177) | 4.64% (392 of 8,440) |
| Version 2 | 29.12% (3,255 of 11,177) | 0.01% (1 of 8,440) |

![Accuracy of the standard and defended model under each attack](images/accuracy_standard_vs_defended.png)

What I take from this:

- **The defense helps, and it is expensive.** Under the 20-step PGD attack the defended model still reads 35.30% of signs correctly, where the standard model reads 0.02%. The price is clean accuracy, which fell from 93.75% to 68.89%, about 25 points.
- **It is far from solved.** 35.30% under attack means the model still gets about two out of three attacked signs wrong.
- **Steering the model got much harder.** The attack that made the standard model read 98.89% of signs as a 30 km/h limit only managed 4.64% on the defended model.
- **The defended model was still learning when I stopped it.** Its validation accuracy went up every single epoch and reached 80.74% clean and 52.52% under PGD at epoch 10. I kept 10 epochs so both models had the same setup. Longer training would probably give better numbers, but I have not measured that. (Validation numbers run higher than test numbers for both models, so compare them only with each other.)

**Is the 35.30% real?** A defended model can look strong just because the attack was too weak. So I attacked it again with a much stronger PGD: 100 steps, a smaller step of 1/255, and 3 random starting points per image, counting an image as correct only if the model gets it right from all 3. Accuracy came out at 34.32%, less than one point below the 20-step number. The one-step FGSM attack was also weaker than PGD, as it should be. Both results suggest the model really is harder to fool and is not just hiding its gradients. This is a check, not a proof: a different attack method could still do better than PGD.

The standard model in this section is a fresh training run. Its numbers differ a little from the first table because GPU training is not fully deterministic. The largest difference is the version 2 targeted attack (29.12% here, 40.64% in the first run).

## Trained weights

The weights of both models from the run above are in `weights/` (6.4 MB each): `baseline.pth` and `pgd_trained.pth`. To load one, run the model cell of either notebook so `TrafficSignModel` is defined, then:

```python
model = TrafficSignModel()
model.load_state_dict(torch.load("weights/pgd_trained.pth", map_location="cpu", weights_only=True))
```

`baseline.pth` is the standard model from the second table. I did not keep the weights from the original run behind the first table.

## What is in the notebooks

`adversarial_attacks_gtsrb.ipynb` runs top to bottom:

1. Downloads the data and trains the classifier (10 epochs, best validation accuracy 99.77%).
2. Implements FGSM, untargeted PGD, and two versions of targeted PGD.
3. Measures accuracy under each attack and checks that every perturbation stays inside the 8/255 limit.
4. Plots original and attacked images side by side.

`adversarial_training_gtsrb.ipynb` also runs top to bottom:

1. Trains the standard model and the defended model with the same settings.
2. Runs the four attacks on both models over the full test set.
3. Runs the stronger 100-step attack on the defended model.
4. Saves both sets of weights, the chart, and every measured number in `results/adversarial_training_results.json`.

## Data

The German Traffic Sign Recognition Benchmark (GTSRB). The notebook downloads it with `torchvision.datasets.GTSRB`, so there is nothing to fetch by hand.

- Dataset page: https://benchmark.ini.rub.de/gtsrb_news.html
- torchvision loader: https://pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html

## Running it

Both notebooks were written for Google Colab on a T4 GPU. Open one in Colab, choose a GPU runtime, and run all cells. They need `torch`, `torchvision`, `numpy`, `pandas` and `matplotlib`. The last cell of the first notebook zips the results and downloads them, which only works in Colab. The second notebook took about 41 minutes from start to finish.

The seed is fixed at 42 for Python, NumPy and PyTorch. GPU runs are still not fully deterministic, so the accuracy figures can come out slightly different from the tables above.

## Limits

These are white-box, digital attacks: the attacker has the model's weights and edits the pixels directly. A real camera system is harder to attack this way.

The defense is only partial. The defended model still gets most attacked signs wrong, and it lost about 25 points of clean accuracy. I only tested it against the kind of attack it was trained on (pixel changes of at most 8/255). Larger changes, or other kinds of attack such as stickers on a real sign, are not tested here.
