# Finding atrial fibrillation in a PPG signal

Atrial fibrillation (AF) is a common heart rhythm problem: the heart beats at irregular times. This project finds it in the light signal of a finger sensor (PPG). Python, with open data.

This is a signal processing project, not a medical device.

## Main result

![Correct answers for people the model has not seen](figures/result.png)

I give two kinds of model different inputs and ask: does this new person have AF?

| Model | Input | Correct people | AUC, 30 s windows |
|---|---|---|---|
| Logistic regression | heart rate | 21 of 33 (47 to 78 %) | 0.64 (0.43 to 0.84) |
| CNN | PPG signal | 25 of 33 (59 to 87 %) | 0.72 (0.54 to 0.87) |
| CNN | gaps between the beats | 33 of 33 (90 to 100 %) | 0.99 (0.98 to 1.00) |
| **Logistic regression** | **five rhythm numbers** | **33 of 33 (90 to 100 %)** | **0.99 (0.98 to 1.00)** |

In brackets: 95 % confidence interval. The data set has 35 people. The AUC uses all good windows (34 people). An answer for a person needs at least 10 good windows (33 people).

**What I learned:** the same small network is weak with the PPG signal and strong with the time between the beats. With few people, the right input made the difference. The simple model is just as good and easy to explain.

## How it works

![Normal rhythm and atrial fibrillation](figures/rhythm.png)

1. **Filter:** 0.5 to 8 Hz, forwards and backwards, so the beats stay where they are in time.
2. **Beats:** the steepest rise of every pulse. Compared with the ECG, the median F1 score is 0.99 for normal rhythm and 0.97 for AF. The worst person has 0.40, most likely because of movement.
3. **Quality:** I keep a 30 s window when its pulses have the same shape. Usual rules also ask for regular beats, but they would throw away AF as bad signal.
4. **Rhythm numbers:** for example, how much the gap changes from one beat to the next.
5. **Models:** tested with 10 groups of people. No person is in training and test at the same time.

## Notebooks

- [01_signal_and_beats.ipynb](01_signal_and_beats.ipynb): filter, beats, comparison with the ECG, signal quality, rhythm numbers
- [02_af_model.ipynb](02_af_model.ipynb): the four models, confidence intervals, other random starts, shuffled labels, effect of bad signal

The shared code is in `ppg.py` (signal: classes `Recording` and `Window`) and `network.py` (class `PulseCNN`).

## Limits

- Only 35 people, all in intensive care, with a finger sensor. A wristband in daily life has much more movement. The confidence intervals do not cover such differences.
- The people have either AF or a normal rhythm. Other irregular rhythms, for example many extra beats, are not tested and could look like AF.
- Two of the 35 people had almost no usable PPG, so they get no answer. I added this rule (at least 10 good windows) after I had seen the problem. Without it, the simple model is wrong for one of them.
- Bad signal gives more false alarms in single windows (specificity 0.90 instead of 0.99). For whole people the quality rule changes little: without it, 34 of 35 are correct.
- I added the CNN on the beat gaps after I had seen that the CNN on the PPG signal is weak.
- The reference beats come from my own simple ECG detector, not from an expert.
- CNN results change a little with every training: with the PPG signal 22 to 25 of 33 people.

## Run it

Made with Python 3.12.

```
pip install -r requirements.txt
python download.py
jupyter lab
```

The download has 38 MB. The second notebook takes about 5 minutes. `pytest` runs small tests without the data.

## Data

MIMIC PERform AF, part of the MIMIC PERform Datasets by Peter H. Charlton and others, [doi:10.5281/zenodo.6807403](https://doi.org/10.5281/zenodo.6807403), license ODbL 1.0. It comes from the [MIMIC-III Waveform Database](https://doi.org/10.13026/c2607m). The data are not in this repository.

- Charlton et al. (2022), Detecting beats in the photoplethysmogram: benchmarking open-source algorithms. [doi:10.1088/1361-6579/ac826d](https://doi.org/10.1088/1361-6579/ac826d)
- AF labels: Bashar et al. (2019), [doi:10.1109/ACCESS.2019.2926199](https://doi.org/10.1109/ACCESS.2019.2926199)
- Source database: Johnson et al. (2016), MIMIC-III, a freely accessible critical care database. [doi:10.1038/sdata.2016.35](https://doi.org/10.1038/sdata.2016.35)

The code has the MIT license.
